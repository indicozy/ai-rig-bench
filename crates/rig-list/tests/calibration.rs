use rig_list::{calibrate_v11, v11_input};
use rig_pack::{GpuSpec, PackV11, Query, V11Input};
use serde_json::Value;

fn repo_file(rel: &str) -> String {
    std::fs::read_to_string(format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR")))
        .unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

fn catalog_model(hf_id: &str) -> Value {
    let models: Value = serde_json::from_str(&repo_file("catalog/models.json")).unwrap();
    models["models"].as_array().unwrap().iter().find(|m| m["hf_id"] == hf_id).cloned().expect("model in catalog")
}

fn gpu_spec_5060ti() -> GpuSpec {
    let gpus: Value = serde_json::from_str(&repo_file("catalog/gpus.json")).unwrap();
    let name = "NVIDIA GeForce RTX 5060 Ti";
    let cat = rig_list::gpu_entry(name, 16384, &gpus).expect("5060 Ti in gpus.json");
    GpuSpec { name: name.into(), vendor: cat.vendor.clone(), bandwidth_gbs: Some(cat.bandwidth_gbs) }
}

fn real_pack() -> PackV11 {
    PackV11::load(format!("{}/../../data/pack/pack-v1.1.json", env!("CARGO_MANIFEST_DIR")))
        .expect("pack-v1.1.json present")
}

/// Quant bytes from the catalog, upper-cased names, as `build_list` passes them.
fn quant_bytes(m: &Value) -> Vec<(String, u64)> {
    m["gguf"]["quants"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.to_uppercase(), v["bytes"].as_u64().unwrap()))
        .collect()
}

/// The same query `rig-list` builds for one card (flash attention on, tg, no token count).
fn query(m: &Value, quant: &str, depth: u32) -> Query {
    let gpu = "NVIDIA GeForce RTX 5060 Ti";
    Query {
        gpu: rig_pack::canon_gpu(gpu),
        backend: rig_list::backend_for(gpu).to_string(),
        model_family: m["family"].as_str().unwrap().to_lowercase(),
        params_b: m["params_b"].as_f64().unwrap(),
        model_bytes: m["gguf"]["quants"][quant]["bytes"].as_u64().unwrap(),
        quant: quant.to_string(),
        test_kind: "tg".into(),
        depth: Some(depth),
        fa: Some(true),
        tokens: None,
    }
}

/// Depth check: rig-list's v1.1 physics for gpt-oss-20b Q4_K_M on the 5060 Ti at depths 0 / 4096 /
/// 16384 must match the Python predict_v11 values within 1%.
#[test]
#[ignore = "needs data/pack/pack-v1.1.json (gitignored); run with --ignored --nocapture"]
fn depth_drop_matches_python_gpt_oss() {
    let pack = real_pack();
    let spec = gpu_spec_5060ti();
    let m = catalog_model("openai/gpt-oss-20b");
    let input = v11_input(&m);
    for (depth, want) in [(0u32, 60.65), (4096, 58.41), (16384, 52.74)] {
        let q = query(&m, "Q4_K_M", depth);
        let got = pack.physics_tps(&q, &input, Some(&spec)).expect("physics answer");
        println!("gpt-oss-20b Q4_K_M depth {depth}: {got:.2} (python {want})");
        assert!((got - want).abs() / want <= 0.01, "depth {depth}: got {got} want {want}");
    }
}

/// Calibrated answer for gpt-oss-20b Q6_K on the 5060 Ti at depth 16384, with the catalog arch.
#[test]
#[ignore = "needs data/pack/pack-v1.1.json (gitignored); run with --ignored --nocapture"]
fn calibrated_gpt_oss_q6k_depth_16384_within_15_percent() {
    let pack = real_pack();
    let spec = gpu_spec_5060ti();
    let m = catalog_model("openai/gpt-oss-20b");
    let input = v11_input(&m);
    let q = query(&m, "Q6_K", 16384);
    let qb = quant_bytes(&m);
    let ids = pack.model_ids_for("openai/gpt-oss-20b").to_vec();
    assert!(!ids.is_empty(), "pack maps gpt-oss-20b to cell model ids");
    let cal = calibrate_v11(&pack, "nvidia-rtx-5060-ti-16gb", &q, &input, Some(&spec), 1.0, &qb, &ids)
        .expect("calibrated answer");
    println!("calibrated: {cal:?}");
    let expect = 101.6 * 11.62 / 12.04;
    assert!((cal.tps - expect).abs() / expect <= 0.15, "got {} expected {expect}", cal.tps);
}

/// Qwen3-8B Q4_K_M at depth 0 on the 5060 Ti: the measured cell, found through the id map.
#[test]
#[ignore = "needs data/pack/pack-v1.1.json (gitignored); run with --ignored --nocapture"]
fn qwen3_8b_q4_k_m_depth_0_is_measured_via_id_map() {
    let pack = real_pack();
    let m = catalog_model("Qwen/Qwen3-8B");
    let ids = pack.model_ids_for("Qwen/Qwen3-8B");
    assert!(!ids.is_empty(), "pack maps Qwen/Qwen3-8B to cell model ids");
    let q = query(&m, "Q4_K_M", 0);
    let cell = ids
        .iter()
        .find_map(|id| pack.measured_config_for("nvidia-rtx-5060-ti-16gb", id, &q))
        .expect("measured cell via the id map");
    println!("qwen3-8b Q4_K_M depth 0: {} tok/s via {}", cell.tps_median, cell.model_id);
    assert!((cell.tps_median - 72.3).abs() / 72.3 <= 0.03, "got {}", cell.tps_median);
}

// Synthetic pack for the unit tests: the committed v1.1 parity fixture, with its cells replaced.

const FIXTURE_GPU: &str = "fixture-gpu-a";

fn fixture_pack(cells: &[(&str, &str, f64)]) -> PackV11 {
    let text = std::fs::read_to_string(format!("{}/../rig-pack/tests/parity_v11.json", env!("CARGO_MANIFEST_DIR")))
        .expect("read parity_v11.json");
    let doc: Value = serde_json::from_str(&text).unwrap();
    let mut pack = doc["pack"].clone();
    let rows: Vec<Value> = cells
        .iter()
        .map(|(quant, model_id, tps)| {
            serde_json::json!({
                "api": "CUDA", "depth_b": 0, "fa": "1", "model_id": model_id, "n_comments": 3, "n_outliers": 0,
                "n_rows": 5, "quant": quant, "test_kind": "tg", "tokens": 128,
                "tps_median": tps, "tps_p25": tps * 0.98, "tps_p75": tps * 1.02,
            })
        })
        .collect();
    pack["cells"] = serde_json::json!({ FIXTURE_GPU: rows });
    pack["catalog_model_ids"] = serde_json::json!({ "test/model": ["llama-7b"] });
    PackV11::from_slice(&serde_json::to_vec(&pack).unwrap()).expect("fixture pack loads")
}

fn fixture_spec() -> GpuSpec {
    GpuSpec { name: "Fixture GPU A".into(), vendor: "nvidia".into(), bandwidth_gbs: Some(448.0) }
}

fn fixture_query(quant: &str) -> Query {
    Query {
        gpu: FIXTURE_GPU.into(),
        backend: "CUDA".into(),
        model_family: "llama".into(),
        params_b: 7.0,
        model_bytes: if quant == "Q4_K_M" { 4_000_000_000 } else { 6_000_000_000 },
        quant: quant.into(),
        test_kind: "tg".into(),
        depth: Some(0),
        fa: Some(true),
        tokens: None,
    }
}

const FIXTURE_QUANT_BYTES: [(&str, u64); 2] = [("Q4_K_M", 4_000_000_000), ("Q6_K", 6_000_000_000)];

fn fixture_quant_bytes() -> Vec<(String, u64)> {
    FIXTURE_QUANT_BYTES.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

fn calibrate_fixture(pack: &PackV11, q: &Query, ids: &[String]) -> Option<rig_list::Calibrated> {
    let input = V11Input { moe: false, arch: None, type_k: None, type_v: None };
    calibrate_v11(pack, FIXTURE_GPU, q, &input, Some(&fixture_spec()), 1.0, &fixture_quant_bytes(), ids)
}

fn physics(pack: &PackV11, q: &Query) -> f64 {
    let input = V11Input { moe: false, arch: None, type_k: None, type_v: None };
    pack.physics_tps(q, &input, Some(&fixture_spec())).expect("physics")
}

#[test]
fn q4_cell_calibrates_q6_query_by_the_physics_ratio() {
    let ids = vec!["llama-7b".to_string()];
    let base = fixture_pack(&[]);
    let p4 = physics(&base, &fixture_query("Q4_K_M"));
    let p6 = physics(&base, &fixture_query("Q6_K"));
    let measured = 1.1 * p4;
    let pack = fixture_pack(&[("Q4_K_M", "llama-7b", measured)]);
    let cal = calibrate_fixture(&pack, &fixture_query("Q6_K"), &ids).expect("calibrated");
    let want = p6 * 1.1;
    assert_eq!(cal.n, 1);
    assert!((cal.r - 1.1).abs() < 1e-9, "r {}", cal.r);
    assert!((cal.tps - want).abs() / want < 1e-9, "got {} want {want}", cal.tps);
}

#[test]
fn calibration_ratio_is_clamped_to_0_5_and_2_5() {
    let ids = vec!["llama-7b".to_string()];
    let base = fixture_pack(&[]);
    let p4 = physics(&base, &fixture_query("Q4_K_M"));
    let p6 = physics(&base, &fixture_query("Q6_K"));
    let high = fixture_pack(&[("Q4_K_M", "llama-7b", 100.0 * p4)]);
    let cal = calibrate_fixture(&high, &fixture_query("Q6_K"), &ids).expect("calibrated");
    assert_eq!(cal.r, 2.5);
    assert!((cal.tps - 2.5 * p6).abs() / (2.5 * p6) < 1e-9);
    let low = fixture_pack(&[("Q4_K_M", "llama-7b", 0.01 * p4)]);
    let cal = calibrate_fixture(&low, &fixture_query("Q6_K"), &ids).expect("calibrated");
    assert_eq!(cal.r, 0.5);
    assert!((cal.tps - 0.5 * p6).abs() / (0.5 * p6) < 1e-9);
}

#[test]
fn no_matching_cells_gives_no_calibration() {
    let ids = vec!["llama-7b".to_string()];
    // A cell under another model id does not count, so the caller keeps the physics answer.
    let other = fixture_pack(&[("Q4_K_M", "other-model", 50.0)]);
    assert!(calibrate_fixture(&other, &fixture_query("Q6_K"), &ids).is_none());
    let none = fixture_pack(&[]);
    assert!(calibrate_fixture(&none, &fixture_query("Q6_K"), &ids).is_none());
}

#[test]
fn calibration_uses_the_first_model_id_with_cells() {
    let ids = vec!["missing-id".to_string(), "llama-7b".to_string()];
    let base = fixture_pack(&[]);
    let p4 = physics(&base, &fixture_query("Q4_K_M"));
    let pack = fixture_pack(&[("Q4_K_M", "llama-7b", 1.5 * p4)]);
    let cal = calibrate_fixture(&pack, &fixture_query("Q4_K_M"), &ids).expect("calibrated");
    assert_eq!(cal.n, 1);
    assert!((cal.r - 1.5).abs() < 1e-9, "r {}", cal.r);
}

#[test]
fn an_implausible_single_report_does_not_calibrate() {
    let ids = vec!["llama-7b".to_string()];
    let with = |tps: f64, n_comments: u32, source: &str| {
        let text = std::fs::read_to_string(format!("{}/../rig-pack/tests/parity_v11.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let doc: Value = serde_json::from_str(&text).unwrap();
        let mut pack = doc["pack"].clone();
        pack["cells"] = serde_json::json!({ FIXTURE_GPU: [{
            "api": "CUDA", "depth_b": 0, "fa": "1", "model_id": "llama-7b", "n_comments": n_comments, "n_outliers": 0,
            "n_rows": 1, "quant": "Q4_K_M", "test_kind": "tg", "tokens": 128,
            "tps_median": tps, "tps_p25": tps, "tps_p75": tps, "sources": [source],
        }] });
        PackV11::from_slice(&serde_json::to_vec(&pack).unwrap()).unwrap()
    };
    let q = fixture_query("Q6_K");
    let p4 = physics(&fixture_pack(&[]), &fixture_query("Q4_K_M"));
    assert!(calibrate_fixture(&with(0.3 * p4, 1, "https://github.com/x"), &q, &ids).is_none());
    assert!(calibrate_fixture(&with(1.3 * p4, 1, "https://github.com/x"), &q, &ids).is_some());
    assert!(calibrate_fixture(&with(0.3 * p4, 3, "https://github.com/x"), &q, &ids).is_some());
    assert!(calibrate_fixture(&with(0.3 * p4, 1, "data/seed/run.jsonl"), &q, &ids).is_some());
}
