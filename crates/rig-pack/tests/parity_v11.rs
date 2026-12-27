//! v1.1 parity: the Rust reader must reproduce the Python reference (`export_parity.py --formula v1.1`)
//! on every case in `parity_v11.json`, and the real `data/pack/pack-v1.1.json` must answer a dense
//! RTX 5060 Ti query as Near.

use std::path::PathBuf;

use rig_pack::{AnyPack, AnyTier, Gate, GpuSpec, Query, V11Input};
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity_v11.json");
    let text = std::fs::read_to_string(path).expect("read parity_v11.json");
    serde_json::from_str(&text).expect("parse parity_v11.json")
}

fn pack_from(doc: &Value) -> AnyPack {
    let bytes = serde_json::to_vec(&doc["pack"]).expect("serialise pack");
    AnyPack::from_slice(&bytes).expect("v1.1 pack loads through AnyPack")
}

/// Build the v1.1 extras from a case's `input` (`moe` sits inside `query`).
fn v11_input(input: &Value) -> V11Input {
    serde_json::from_value(serde_json::json!({
        "moe": input["query"]["moe"],
        "arch": input["arch"],
        "type_k": input["type_k"],
        "type_v": input["type_v"],
    }))
    .expect("v11 input")
}

fn tier_name(t: AnyTier) -> &'static str {
    match t {
        AnyTier::Measured => "measured",
        AnyTier::Near => "near",
        AnyTier::Rough => "rough",
        AnyTier::Estimated => "estimated",
    }
}

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-9 * want.abs().max(1.0)
}

#[test]
fn all_cases_match_python_reference() {
    let doc = fixture();
    let pack = pack_from(&doc);
    assert_eq!(pack.version(), "v1");
    let cases = doc["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 33, "fixture must carry 33 cases");

    let gate = Gate::default();
    let mut failures = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap_or("?");
        let q: Query = serde_json::from_value(case["input"]["query"].clone()).expect("query");
        let spec: Option<GpuSpec> =
            serde_json::from_value(case["input"]["spec"].clone()).expect("spec");
        let extra = v11_input(&case["input"]);
        let got = pack.query_v11(&q, &extra, &gate, spec.as_ref());
        let want = &case["expected"];
        match (got, want.is_null()) {
            (None, true) => {}
            (Some(g), false) => {
                let tier = want["tier"].as_str().expect("tier");
                let ok = tier_name(g.tier) == tier
                    && close(g.tps, want["tps"].as_f64().unwrap())
                    && close(g.low, want["low"].as_f64().unwrap())
                    && close(g.high, want["high"].as_f64().unwrap());
                if !ok {
                    failures.push(format!("case {i} {name}: got {g:?}, want {want}"));
                }
            }
            (got, _) => failures.push(format!("case {i} {name}: got {got:?}, want {want}")),
        }
    }
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}

/// Real pack: a dense qwen3-8b-like Q4_K_M row on an RTX 5060 Ti at depth 0 is Near, near 72.3 tok/s.
#[test]
#[ignore = "needs data/pack/pack-v1.1.json"]
fn real_pack_rtx5060ti_dense_is_near() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/pack/pack-v1.1.json");
    if !path.exists() {
        eprintln!("skip: {} absent", path.display());
        return;
    }
    let pack = AnyPack::load(&path).expect("real pack-v1.1.json loads");
    let q: Query = serde_json::from_value(serde_json::json!({
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "backend": "CUDA",
        "model_family": "qwen",
        "params_b": 8.2,
        "model_bytes": 5_030_000_000u64,
        "quant": "Q4_K_M",
        "test_kind": "tg",
        "depth": 0,
        "fa": true,
        "tokens": null,
    }))
    .expect("query");
    let spec = GpuSpec {
        name: "NVIDIA GeForce RTX 5060 Ti".into(),
        vendor: "nvidia".into(),
        bandwidth_gbs: Some(448.0),
    };
    let extra = V11Input {
        moe: false,
        arch: Some(
            serde_json::from_value(serde_json::json!({
                "num_hidden_layers": 36,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "hidden_size": 4096,
                "params_b": 8.2,
            }))
            .expect("arch"),
        ),
        type_k: None,
        type_v: None,
    };
    let est = pack
        .query_v11(&q, &extra, &Gate::default(), Some(&spec))
        .expect("answer");
    println!("tps={} low={} high={} tier={:?}", est.tps, est.low, est.high, est.tier);
    assert_eq!(est.tier, AnyTier::Near);
    assert!((est.tps - 72.3).abs() <= 0.15 * 72.3, "tps {} not within 15% of 72.3", est.tps);
}

#[test]
#[ignore = "needs data/pack/pack-v1.1.json"]
fn real_pack_archless_dense_depth_8192_uses_fallback() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/pack/pack-v1.1.json");
    if !path.exists() {
        eprintln!("skip: {} absent", path.display());
        return;
    }
    let pack = AnyPack::load(&path).expect("real pack-v1.1.json loads");
    let q: Query = serde_json::from_value(serde_json::json!({
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "backend": "CUDA",
        "model_family": "llama",
        "params_b": 13.0,
        "model_bytes": 7_408_818_586u64,
        "quant": "Q4_0",
        "test_kind": "tg",
        "depth": 8192,
        "fa": true,
        "tokens": null,
    }))
    .expect("query");
    let spec = GpuSpec {
        name: "NVIDIA GeForce RTX 5060 Ti".into(),
        vendor: "nvidia".into(),
        bandwidth_gbs: Some(448.0),
    };
    let extra = V11Input {
        moe: false,
        arch: None,
        type_k: None,
        type_v: None,
    };
    assert!(pack.query_v11(&q, &extra, &Gate::default(), Some(&spec)).is_some(),
        "arch-less dense depth 8192 must take the fallback_v1 route, not None");
}
