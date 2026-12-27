//! The pack's residual bands (`intervals`): the tier table, and the band for a GPU row.
//! Everything here is read from the pack at render time. Nothing is typed in.

use anyhow::{Context, Result};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Tier keys in display order, with a reader label.
pub const TIERS: [(&str, &str); 6] = [
    ("dense_seen", "Dense model, card seen in the fit"),
    ("depth_seen", "Dense model with KV depth, seen"),
    ("moe_seen", "MoE model, seen"),
    ("dense_unseen", "Dense model, card left out"),
    ("depth_unseen", "Dense model with KV depth, card left out"),
    ("moe_unseen", "MoE model, card left out"),
];

/// A band for one row: the factors on the point estimate, and the share of held-out runs inside.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    pub usable: bool,
    /// Measured coverage out of 10, rounded from `coverage80`.
    pub k_of_10: Option<u32>,
    pub low_ratio: f64,
    pub high_ratio: f64,
}

/// The `intervals` block of the pack, if it has one.
pub struct Bands {
    intervals: Option<Value>,
}

impl Bands {
    /// Read the pack file again as JSON. The typed reader does not keep the pooled fields.
    pub fn load(pack: &Path) -> Result<Self> {
        let text = fs::read_to_string(pack)
            .with_context(|| format!("reading {}", pack.display()))?;
        let value: Value = serde_json::from_str(&text).context("pack is not JSON")?;
        Ok(Self {
            intervals: value.get("intervals").cloned(),
        })
    }

    fn tier(&self, key: &str) -> Option<&Value> {
        self.intervals.as_ref()?.get("tiers")?.get(key)
    }

    /// The band for a row. `moe` picks the MoE tiers; `seen` picks the 10-fold tiers over the
    /// leave-one-card-out tiers. Depth rows use the dense tiers (the pack's depth tiers are not
    /// shown per row).
    pub fn band(&self, moe: bool, seen: bool) -> Option<Band> {
        let kind = if moe { "moe" } else { "dense" };
        let key = format!("{kind}_{}", if seen { "seen" } else { "unseen" });
        let t = self.tier(&key)?;
        let q10 = num(t, "q10");
        let q90 = num(t, "q90");
        let usable = t.get("usable").and_then(Value::as_bool).unwrap_or(false);
        Some(Band {
            usable: usable && q10.is_some() && q90.is_some(),
            k_of_10: num(t, "coverage80").map(|c| (c * 10.0).round() as u32),
            low_ratio: q10.map_or(1.0, f64::exp),
            high_ratio: q90.map_or(1.0, f64::exp),
        })
    }

    /// The pack's rule text, as written by the builder.
    pub fn rule(&self) -> Option<String> {
        self.intervals
            .as_ref()?
            .get("rule")?
            .as_str()
            .map(str::to_string)
    }

    /// The tier table rows: tier, runs, range as percent, measured coverage, note.
    pub fn tier_rows(&self) -> Vec<[String; 5]> {
        TIERS
            .iter()
            .map(|(key, label)| {
                let Some(t) = self.tier(key) else {
                    return [label.to_string(), "–".into(), "no checked range".into(), "–".into(), "no data in pack".into()];
                };
                let n = t.get("n").and_then(Value::as_u64).map_or("–".to_string(), |n| n.to_string());
                let usable = t.get("usable").and_then(Value::as_bool).unwrap_or(false);
                let (q10, q90) = (num(t, "q10"), num(t, "q90"));
                let range = match (usable, q10, q90) {
                    (true, Some(lo), Some(hi)) => format!(
                        "{} to {}",
                        pct(lo.exp()),
                        pct(hi.exp())
                    ),
                    _ => "no checked range".to_string(),
                };
                let coverage = match num(t, "coverage80") {
                    Some(c) => format!("{:.0}% ({} of 10)", c * 100.0, (c * 10.0).round() as u32),
                    None => "no coverage (one group)".to_string(),
                };
                let note = match t.get("pooled_from").and_then(Value::as_str) {
                    Some(from) => {
                        let subset = t.get("subset_n").and_then(Value::as_u64).unwrap_or(0);
                        let sub_cov = num(t, "subset_coverage80")
                            .map_or("–".to_string(), |c| format!("{:.0}%", c * 100.0));
                        format!("pooled with {from}; {subset} depth runs, {sub_cov} inside")
                    }
                    None => String::new(),
                };
                [label.to_string(), n, range, coverage, note]
            })
            .collect()
    }
}

fn num(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

/// A ratio as a signed percent change: 0.8 becomes "-20%".
fn pct(ratio: f64) -> String {
    format!("{:+.0}%", (ratio - 1.0) * 100.0)
}
