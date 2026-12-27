//! Canonicalisation of GPU names, backend strings and depth buckets.
//! Ports `canon_gpu`, `canon_api` and the depth rule from `docs/model/pack-schema.md`.

use std::sync::OnceLock;

use regex::Regex;

const ALIASES: &[(&str, &str)] = &[
    ("strix halo", "Radeon 8060S"),
    ("strixhalo", "Radeon 8060S"),
    ("dgx spark", "GB10"),
];

const TOKEN_CASE: &[(&str, &str)] = &[
    ("rtx", "RTX"),
    ("gtx", "GTX"),
    ("rx", "RX"),
    ("xt", "XT"),
    ("xtx", "XTX"),
    ("gre", "GRE"),
    ("ti", "Ti"),
    ("super", "SUPER"),
    ("arc", "Arc"),
    ("pro", "Pro"),
    ("max", "Max"),
    ("ultra", "Ultra"),
    ("xe", "Xe"),
    ("amd", "AMD"),
];

const API_TABLE: &[(&str, &str)] = &[
    ("cuda", "CUDA"),
    ("rocm", "ROCm"),
    ("vulkan", "Vulkan"),
    ("sycl", "SYCL"),
    ("metal", "Metal"),
    ("mtl", "Metal"),
    ("cpu", "CPU"),
    ("opencl", "OpenCL"),
    ("openvino", "OpenVINO"),
    ("rpc", "RPC"),
    ("blas", "BLAS"),
];

struct GpuRegexes {
    vendor: Regex,
    gforce: Regex,
    radeon: Regex,
    rtx_split: Regex,
    suffix_split: Regex,
    mx_split: Regex,
}

fn gpu_regexes() -> &'static GpuRegexes {
    static RE: OnceLock<GpuRegexes> = OnceLock::new();
    RE.get_or_init(|| GpuRegexes {
        vendor: Regex::new(r"(?i)^(?:NVIDIA|AMD|Intel|Apple)\s+").unwrap(),
        gforce: Regex::new(r"(?i)^(?:GeForce|Tesla|Quadro)\s+").unwrap(),
        // Python: strip "Radeon " only when followed by RX\b (lookahead). Captured instead,
        // since the regex crate has no lookahead; the replacement keeps the RX.
        radeon: Regex::new(r"(?i)^Radeon\s+(RX\b)").unwrap(),
        // Python: (?=\d) lookahead, so the digit is captured and re-emitted.
        rtx_split: Regex::new(r"(?i)^(RTX|GTX|RX)(\d)").unwrap(),
        suffix_split: Regex::new(r"(\d)(XTX|XT|Ti|TI|SUPER|Super|GRE)\b").unwrap(),
        mx_split: Regex::new(r"(?i)^(M\d)(Max|Pro|Ultra)$").unwrap(),
    })
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Canonical GPU name, as in `resolve.py::canon_gpu`.
pub fn canon_gpu(raw: &str) -> String {
    let re = gpu_regexes();
    let mut s = collapse_whitespace(raw.trim());
    s = re.vendor.replace(&s, "").into_owned();
    s = re.gforce.replace(&s, "").into_owned();
    s = re.radeon.replace(&s, "${1}").into_owned();
    s = re.rtx_split.replace(&s, "${1} ${2}").into_owned();
    s = re.suffix_split.replace_all(&s, "${1} ${2}").into_owned();
    s = re.mx_split.replace(&s, "${1} ${2}").into_owned();
    let s = collapse_whitespace(&s);

    if let Some((_, v)) = ALIASES.iter().find(|(k, _)| *k == s.to_lowercase()) {
        return (*v).to_string();
    }
    let words: Vec<String> = s
        .split(' ')
        .map(|w| {
            let lower = w.to_lowercase();
            match TOKEN_CASE.iter().find(|(k, _)| *k == lower) {
                Some((_, v)) => (*v).to_string(),
                None => w.to_string(),
            }
        })
        .collect();
    let joined = words.join(" ");
    match ALIASES.iter().find(|(k, _)| *k == joined.to_lowercase()) {
        Some((_, v)) => (*v).to_string(),
        None => joined,
    }
}

/// Canonical compute API from a backend list, as in `canon_api`.
///
/// Splits on commas, trims, lower-cases. Drops `rpc` and `blas` unless they are the only
/// tokens, takes the first token and maps it through the API table. Unknown tokens keep
/// their trimmed raw text.
pub fn canon_api(raw: &str) -> String {
    let tokens: Vec<(&str, String)> = raw
        .split(',')
        .map(|t| {
            let trimmed = t.trim();
            (trimmed, trimmed.to_lowercase())
        })
        .collect();
    let kept: Vec<&(&str, String)> = tokens
        .iter()
        .filter(|(_, low)| low != "rpc" && low != "blas")
        .collect();
    let (orig, low) = if kept.is_empty() { &tokens[0] } else { kept[0] };
    match API_TABLE.iter().find(|(k, _)| k == low) {
        Some((_, v)) => (*v).to_string(),
        None => (*orig).to_string(),
    }
}

/// Depth bucket: 0 for no depth, otherwise `2^round(log2(depth))`.
pub fn depth_bucket(depth: Option<u32>) -> u32 {
    match depth {
        None | Some(0) => 0,
        Some(d) => {
            let k = (d as f64).log2().round() as u32;
            (1u64 << k.min(32)).min(u32::MAX as u64) as u32
        }
    }
}

/// `fa` level string: `"1"` on, `"0"` off, `"unknown"` otherwise.
pub fn fa_level(fa: Option<bool>) -> &'static str {
    match fa {
        Some(true) => "1",
        Some(false) => "0",
        None => "unknown",
    }
}

/// Model id `family-label`, label = `f"{params_b:g}"` with `.` -> `p`, plus `b`.
pub fn model_id(family: &str, params_b: f64) -> String {
    let label = python_g(params_b).replace('.', "p");
    format!("{}-{}b", family.to_lowercase(), label)
}

/// Python's `format(x, "g")` (precision 6).
pub fn python_g(x: f64) -> String {
    const P: i32 = 6;
    if x == 0.0 {
        return "0".to_string();
    }
    let sci = format!("{:.*e}", (P - 1) as usize, x);
    let (mant, exp) = sci
        .split_once('e')
        .expect("scientific format has an exponent");
    let exp: i32 = exp.parse().expect("exponent is an integer");
    if (-4..P).contains(&exp) {
        let decimals = (P - 1 - exp) as usize;
        strip_fraction_zeros(&format!("{:.*}", decimals, x))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip_fraction_zeros(mant), sign, exp.abs())
    }
}

fn strip_fraction_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canon_gpu_doc_examples() {
        let cases = [
            ("NVIDIA GeForce RTX 5060 Ti", "RTX 5060 Ti"),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", "RTX 4070 Ti SUPER"),
            ("NVIDIA GeForce RTX 4070 ti super", "RTX 4070 Ti SUPER"),
            ("RTX3090", "RTX 3090"),
            ("RX 7800XT", "RX 7800 XT"),
            ("Radeon RX 7900 XTX", "RX 7900 XTX"),
            ("Tesla V100", "V100"),
            ("M2Max", "M2 Max"),
            ("Strix Halo", "Radeon 8060S"),
            ("DGX Spark", "GB10"),
            ("  NVIDIA   GeForce   GTX 1080 ", "GTX 1080"),
            ("AMD Radeon RX 6800 XT", "RX 6800 XT"),
            ("Apple M4 Max", "M4 Max"),
            ("Intel Arc A770", "Arc A770"),
            ("GeForce RTX 3060 Laptop GPU", "RTX 3060 Laptop GPU"),
        ];
        for (raw, want) in cases {
            assert_eq!(canon_gpu(raw), want, "canon_gpu({raw:?})");
        }
    }

    #[test]
    fn canon_api_cases() {
        assert_eq!(canon_api("CUDA"), "CUDA");
        assert_eq!(canon_api("cuda"), "CUDA");
        assert_eq!(canon_api("RPC,Vulkan"), "Vulkan");
        assert_eq!(canon_api("mtl"), "Metal");
        assert_eq!(canon_api("RPC"), "RPC");
        assert_eq!(canon_api("Kompute"), "Kompute");
    }

    #[test]
    fn depth_bucket_cases() {
        assert_eq!(depth_bucket(None), 0);
        assert_eq!(depth_bucket(Some(0)), 0);
        assert_eq!(depth_bucket(Some(3000)), 4096);
        assert_eq!(depth_bucket(Some(8192)), 8192);
    }

    #[test]
    fn python_g_cases() {
        assert_eq!(python_g(7.0), "7");
        assert_eq!(python_g(1.5), "1.5");
        assert_eq!(python_g(6.74), "6.74");
        assert_eq!(python_g(0.5), "0.5");
        assert_eq!(model_id("llama", 7.0), "llama-7b");
        assert_eq!(model_id("Llama", 1.5), "llama-1p5b");
    }
}
