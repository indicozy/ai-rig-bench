//! v1 parity: the Rust reader must reproduce the Python reference (`export_parity.py`, `predict_v1`)
//! on every case in `parity_v1.json`, and the hide gate must apply per path.

use std::path::PathBuf;

use rig_pack::{AnyPack, AnyTier, Gate, GpuSpec, Query};
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity_v1.json");
    let text = std::fs::read_to_string(path).expect("read parity_v1.json");
    serde_json::from_str(&text).expect("parse parity_v1.json")
}

fn pack_from(doc: &Value) -> AnyPack {
    let bytes = serde_json::to_vec(&doc["pack"]).expect("serialise pack");
    AnyPack::from_slice(&bytes).expect("v1 pack loads through AnyPack")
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
    assert_eq!(cases.len(), 25, "fixture must carry 25 cases");

    let gate = Gate::default();
    let mut failures = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let q: Query = serde_json::from_value(case["query"].clone()).expect("query");
        let spec: Option<GpuSpec> = serde_json::from_value(case["spec"].clone()).expect("spec");
        let got = pack.query(&q, &gate, spec.as_ref());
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
                    failures.push(format!("case {i}: got {g:?}, want {want}"));
                }
            }
            (got, _) => failures.push(format!("case {i}: got {got:?}, want {want}")),
        }
    }
    assert!(
        failures.is_empty(),
        "parity failures:\n{}",
        failures.join("\n")
    );
}

/// Set one backtest MdAPE in a copy of the fixture and reload.
fn pack_with_mdape(which: &str, value: f64) -> AnyPack {
    let mut doc = fixture();
    doc["pack"]["backtest"][which]["overall"]["pred1"]["mdape"] = Value::from(value);
    pack_from(&doc)
}

fn case_query(doc: &Value, i: usize) -> (Query, Option<GpuSpec>) {
    let case = &doc["cases"][i];
    (
        serde_json::from_value(case["query"].clone()).unwrap(),
        serde_json::from_value(case["spec"].clone()).unwrap(),
    )
}

#[test]
fn gate_applies_per_path() {
    let doc = fixture();
    let gate = Gate::default();
    // Case 8: a seen GPU (Near). Case 17: an unseen GPU (Rough). Both are non-null in the fixture.
    let (near_q, near_s) = case_query(&doc, 8);
    let (rough_q, rough_s) = case_query(&doc, 17);
    assert_eq!(
        pack_from(&doc)
            .query(&near_q, &gate, near_s.as_ref())
            .map(|e| e.tier),
        Some(AnyTier::Near)
    );
    assert_eq!(
        pack_from(&doc)
            .query(&rough_q, &gate, rough_s.as_ref())
            .map(|e| e.tier),
        Some(AnyTier::Rough)
    );

    // Cv10 above the gate hides Near but leaves Rough alone.
    let p = pack_with_mdape("cv10", 0.5);
    assert!(p.query(&near_q, &gate, near_s.as_ref()).is_none());
    assert!(p.query(&rough_q, &gate, rough_s.as_ref()).is_some());

    // Logo above the gate hides Rough but leaves Near alone.
    let p = pack_with_mdape("logo", 0.5);
    assert!(p.query(&rough_q, &gate, rough_s.as_ref()).is_none());
    assert!(p.query(&near_q, &gate, near_s.as_ref()).is_some());
}

#[test]
fn measured_cells_need_no_spec() {
    let doc = fixture();
    let pack = pack_from(&doc);
    let (q, _) = case_query(&doc, 0);
    let e = pack.query(&q, &Gate::default(), None).expect("measured");
    assert_eq!(e.tier, AnyTier::Measured);
}

#[test]
fn v0_fixture_still_routes_through_any_pack() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity.json");
    let text = std::fs::read_to_string(path).expect("read parity.json");
    let doc: Value = serde_json::from_str(&text).expect("parse parity.json");
    let bytes = serde_json::to_vec(&doc["pack"]).expect("serialise pack");
    let pack = AnyPack::from_slice(&bytes).expect("v0 loads through AnyPack");
    assert_eq!(pack.version(), "v0");
}

/// Real pack check: `cargo test -p rig-pack -- --ignored`. Skips when the data file is absent.
#[test]
#[ignore]
fn real_pack_v1_rtx_5060_ti_tg_near() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/pack/pack-v1.json");
    if !path.exists() {
        eprintln!("skip: {} not found", path.display());
        return;
    }
    let pack = AnyPack::load(&path).expect("real pack-v1.json loads");
    assert_eq!(pack.version(), "v1");

    let text = std::fs::read_to_string(&path).expect("read pack");
    let doc: Value = serde_json::from_str(&text).expect("parse pack");
    let bw = doc["gpus"]
        .as_array()
        .expect("gpus array")
        .iter()
        .find(|g| g["canonical_id"] == "nvidia-rtx-5060-ti-16gb")
        .and_then(|g| g["bandwidth_gbs"].as_f64())
        .expect("bandwidth for nvidia-rtx-5060-ti-16gb");

    let q = Query {
        gpu: "NVIDIA GeForce RTX 5060 Ti".into(),
        backend: "CUDA".into(),
        model_family: "probe".into(),
        params_b: 3.56,
        model_bytes: (3.56 * 1_073_741_824.0_f64).round() as u64,
        quant: "Q4_0".into(),
        test_kind: "tg".into(),
        depth: None,
        // Flash attention on is the reference level; `None` (unknown) would give about 84.6.
        fa: Some(true),
        tokens: None,
    };
    let spec = GpuSpec {
        name: "NVIDIA GeForce RTX 5060 Ti".into(),
        vendor: "nvidia".into(),
        bandwidth_gbs: Some(bw),
    };
    let e = pack
        .query(&q, &Gate::default(), Some(&spec))
        .expect("RTX 5060 Ti tg estimate");
    assert_eq!(
        e.tier,
        AnyTier::Near,
        "seen GPU, no measured cell for family probe"
    );
    let want = 88.3;
    assert!(
        (e.tps - want).abs() / want <= 0.01,
        "tps {} not within 1% of {want}",
        e.tps
    );
}
