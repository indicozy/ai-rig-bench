//! Text of the static pages that carry tables or code: /methodology/ and /get/.
//! Plain sentences. Numbers come from the pack at render time.

use super::bands::Bands;
use super::xml_escape;

/// The terminal screenshot: the 120 by 36 list golden.
const LIST_SCREENSHOT: &str = include_str!("../../../rig-tui/tests/golden/list_120x36.txt");

const REPO: &str = "https://github.com/indicozy/ai-rig-bench";
/// The release that /get/ offers. Change both lines after a new release is published.
const RELEASE: &str = "https://github.com/indicozy/ai-rig-bench/releases/download/v0.1.0";
const ASSET: &str = "airig-v0.1.0-x86_64-linux.tar.gz";

fn p(text: &str) -> String {
    format!("<p>{}</p>\n", xml_escape(text))
}

fn h2(text: &str) -> String {
    format!("<h2>{}</h2>\n", xml_escape(text))
}

fn pre(text: &str) -> String {
    format!("<pre><code>{}</code></pre>\n", xml_escape(text))
}

fn list(items: &[String]) -> String {
    let mut out = String::from("<ul>\n");
    for item in items {
        out.push_str(&format!("<li>{item}</li>\n"));
    }
    out.push_str("</ul>\n");
    out
}

/// The /methodology/ body. `results` is the number of measured result rows in this build.
pub fn methodology(bands: &Bands, results: usize) -> String {
    let mut out = String::new();

    out.push_str(&h2("What we predict"));
    out.push_str(&p(
        "We predict how fast a model generates tokens on one GPU, or on a rig with a GPU and system RAM. \
         The list shows a prediction for each model and quant that fits on the rig.",
    ));

    out.push_str(&h2("The formula"));
    out.push_str(&p(
        "Speed is the card's efficiency times its memory bandwidth, divided by the bytes read for each token. \
         The bytes read are the weights the model uses for one token, plus the KV cache at the context depth.",
    ));
    out.push_str(&p(
        "A longer context means a bigger KV cache. Each token then reads more bytes, so the speed is lower.",
    ));

    out.push_str(&h2("Where the data comes from"));
    out.push_str(&p(&format!(
        "The fit uses measured llama.cpp results from public GitHub discussions. This build holds {results} result rows. \
         Each row keeps the card, model, quant, engine and test it came from.",
    )));

    out.push_str(&h2("How to read a range"));
    out.push_str(&p(
        "A range is a band around the predicted speed. Its low and high ends are the 10th and 90th percentiles \
         of the error on runs we did not use to fit the model.",
    ));
    out.push_str(&p(
        "We show a band only when it passes the 80% rule: between 72% and 88% of held-out runs must fall inside it, \
         and the tier must have at least 60 runs. We check this out of fold. Each fold, or each card we leave out, \
         is scored against a model fitted on the rest.",
    ));
    out.push_str(&p(
        "When a speed says 8 of 10, it means that 8 of 10 similar runs fell inside its range in this check.",
    ));
    out.push_str(&p(
        "A tier that fails the rule shows no range. A rough guess has a tilde and no range.",
    ));
    out.push_str(&tier_table(bands));

    out.push_str(&h2("Where it is weak"));
    out.push_str(&list(&[
        "MoE models have fewer runs per tier, so their ranges are less certain.".to_string(),
        "A card with no runs of its own gets its figure from the other cards. Its range is from the leave-one-card-out tier.".to_string(),
        "Some cards have few runs. Their ranges are wider, or missing.".to_string(),
        "Offload, where part of the model sits in system RAM, depends on the RAM and the CPU. Its range is wider.".to_string(),
        "Outliers are marked in the data and left out of the median and the range. A measured number is never mixed with another setup.".to_string(),
    ]));
    out.push_str(&p(
        "For other engines we ran five models on one or two RTX 5060 Ti cards. The ratios are rough. \
         Some come from a single model.",
    ));

    out.push_str(&h2("Your rig"));
    out.push_str(&p(
        "airig reads what it can from this machine: the GPU, its power limit and default, its clock limits, \
         VRAM, system RAM modules and speed, the CPU governor and turbo state, and the PCIe link width. \
         It does not load the GPU to read these.",
    ));
    out.push_str(&p(
        "Some readings change the estimate. The app names each change and tags it estimated adjustment. \
         Only the RAM reading moves the point estimate. The other readings widen the range, or the app only shows them.",
    ));
    out.push_str(&list(&[
        "GPU power limit below the default: the low end of the range is widened by 15%. The point estimate does not change. \
         The evidence is one card model, where capped and clock-limited runs lost 8 to 18% decode speed and 33 to 39% prompt reading \
         (docs/seed/2026-12-16-power-150w-vs-180w.md).".to_string(),
        "Clock limit active: the same 15% widening. The app does not apply it a second time when the power limit also applies.".to_string(),
        "System RAM channels and speed: used for offload and CPU modes only. A measured probe wins over the reading.".to_string(),
        "CPU turbo off or powersave governor: in offload and CPU modes, the low end of the range is widened by 15%.".to_string(),
        "PCIe link width of x4 or less: shown, not applied. It slows the model load, not the speed after the load.".to_string(),
        "Memory clock: shown in the rig panel, not applied.".to_string(),
    ]));
    out
}

/// The tier table, rendered from the pack's `intervals.tiers`.
fn tier_table(bands: &Bands) -> String {
    let mut out = String::new();
    if let Some(rule) = bands.rule() {
        out.push_str(&p(&format!("The pack states the rule as: {rule}")));
    }
    out.push_str("<div class=\"table-wrap\">\n<table>\n<thead><tr><th>Tier</th><th>Runs</th><th>Range</th><th>Measured coverage</th><th>Note</th></tr></thead>\n<tbody>\n");
    for row in bands.tier_rows() {
        out.push_str("<tr>");
        for cell in &row {
            out.push_str(&format!("<td>{}</td>", xml_escape(cell)));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    out
}

/// The /get/ body: what the app needs, the download and a sample screen.
pub fn get() -> String {
    let mut out = String::new();

    out.push_str(&h2("What airig is"));
    out.push_str(&p(
        "airig is a terminal program. It reads your machine, then lists the models that run on it, \
         with the speed and the range for each. It uses the same data pack as this site.",
    ));

    out.push_str(&h2("Download"));
    out.push_str(&p(
        "airig 0.1.0 needs 64-bit Linux (x86_64) and an NVIDIA card with its driver. Version 0.2 will add AMD Radeon cards. Built-in graphics and Intel cards are not supported.",
    ));
    out.push_str(&format!(
        "<p><a href=\"{RELEASE}/{ASSET}\">Download airig 0.1.0 for Linux</a> (5 MB). The <a href=\"{RELEASE}/SHA256SUMS\">checksum file</a> and the <a href=\"{REPO}\">source code</a> are on GitHub.</p>\n"
    ));
    out.push_str(&p("Or download it, check it and start it in a terminal:"));
    out.push_str(&pre(&format!(
        "curl -LO {RELEASE}/{ASSET}\ncurl -LO {RELEASE}/SHA256SUMS\nsha256sum -c SHA256SUMS\ntar -xzf {ASSET}\n./airig"
    )));

    out.push_str(&h2("What it looks like"));
    out.push_str(&p("The list at 120 by 36 characters, with demo data:"));
    out.push_str(&pre(&LIST_SCREENSHOT.replace("PLACEHOLDER DATA", "       demo data")));

    out
}
