//! T7: a usable calibrated tier gives the q10..q90 band (kind Checked); otherwise the MdAPE band.

use std::path::PathBuf;

use rig_pack::{AnyKind, AnyPack, AnyTier, Gate, GpuSpec, Query, V11Input};
use serde_json::{Value, json};

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity_v11.json");
    let text = std::fs::read_to_string(path).expect("read parity_v11.json");
    serde_json::from_str(&text).expect("parse parity_v11.json")
}

fn tiers(usable: bool) -> Value {
    let keys = [
        "dense_seen", "depth_seen", "moe_seen", "dense_unseen", "depth_unseen", "moe_unseen",
    ];
    let tier = json!({"n": 77, "q10": -0.1, "q25": -0.05, "q50": 0.0, "q75": 0.05,
        "q90": 0.2, "coverage80": 0.8, "usable": usable});
    let map: serde_json::Map<String, Value> =
        keys.iter().map(|k| (k.to_string(), tier.clone())).collect();
    json!({"rule": "tps*exp(q10)..tps*exp(q90)", "tiers": map})
}

/// The first parity case the v1.1 path answers, with its query and extras.
fn answered(pack: &AnyPack, doc: &Value) -> (Query, V11Input, Option<GpuSpec>, rig_pack::AnyEstimate) {
    for case in doc["cases"].as_array().expect("cases") {
        let q: Query = serde_json::from_value(case["input"]["query"].clone()).expect("query");
        let spec: Option<GpuSpec> =
            serde_json::from_value(case["input"]["spec"].clone()).expect("spec");
        let extra: V11Input = serde_json::from_value(json!({
            "moe": case["input"]["query"]["moe"],
            "arch": case["input"]["arch"],
            "type_k": case["input"]["type_k"],
            "type_v": case["input"]["type_v"],
        }))
        .expect("v11 input");
        let est = pack.query_v11(&q, &extra, &Gate::default(), spec.as_ref());
        // Physics path only: the measured-cell path has its own (Spread) band.
        if let Some(est) = est.filter(|e| matches!(e.tier, AnyTier::Near | AnyTier::Rough)) {
            return (q, extra, spec, est);
        }
    }
    panic!("no parity case answered");
}

fn load(doc: &Value) -> AnyPack {
    AnyPack::from_slice(&serde_json::to_vec(&doc["pack"]).unwrap()).expect("pack loads")
}

#[test]
fn usable_tier_gives_checked_band_from_q10_q90() {
    let mut doc = fixture();
    let base = answered(&load(&doc), &doc);
    doc["pack"]["intervals"] = tiers(true);
    let pack = load(&doc);
    let (q, extra, spec, est) = answered(&pack, &doc);
    let got = pack.query_v11(&q, &extra, &Gate::default(), spec.as_ref()).unwrap();
    assert_eq!(got.tps, base.3.tps);
    assert_eq!(got.kind, AnyKind::Checked);
    assert_eq!(got.n_runs, Some(77));
    assert!((got.low - got.tps * (-0.1f64).exp()).abs() < 1e-9);
    assert!((got.high - got.tps * 0.2f64.exp()).abs() < 1e-9);
    assert_eq!(est.kind, AnyKind::Checked);
    assert_ne!(got.tier, AnyTier::Estimated);
}

#[test]
fn unusable_tier_or_missing_key_keeps_mdape_band() {
    let mut doc = fixture();
    let base = answered(&load(&doc), &doc);
    assert_eq!(base.3.kind, AnyKind::Typical);

    doc["pack"]["intervals"] = tiers(false);
    let pack = load(&doc);
    let (q, extra, spec, _) = answered(&pack, &doc);
    let got = pack.query_v11(&q, &extra, &Gate::default(), spec.as_ref()).unwrap();
    assert_eq!(got.kind, AnyKind::Typical);
    assert_eq!((got.low, got.high, got.n_runs), (base.3.low, base.3.high, base.3.n_runs));

    doc["pack"].as_object_mut().unwrap().remove("intervals");
    let pack = load(&doc);
    let got = pack.query_v11(&q, &extra, &Gate::default(), spec.as_ref()).unwrap();
    assert_eq!(got.kind, AnyKind::Typical);
    assert_eq!((got.low, got.high), (base.3.low, base.3.high));
}
