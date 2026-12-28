use rig_list::{ListOpts, build_list};
use rig_pack::{AnyPack, AnyTier, Gate, GpuSpec, Query, V11Input};
use rig_predict::{Device, FitOptions, Host, Mode as PMode, ModelArch, ModelFile, fit};
use rig_types::{Cpu, Gpu, ListEntry, Mode, OtherGpu, RamModule, RangeKind, Rig, Tier, OTHER_INTEGRATED};
use serde_json::Value;


fn repo_file(rel: &str) -> String {
    std::fs::read_to_string(format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR")))
        .unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

fn catalogs() -> (Value, Value) {
    let models: Value = serde_json::from_str(&repo_file("catalog/models.json")).unwrap();
    let gpus: Value = serde_json::from_str(&repo_file("catalog/gpus.json")).unwrap();
    (models, gpus)
}

/// Two RTX 5060 Ti 16 GB on x8 and x4 slots, 31 GB RAM, DDR5-5600.
fn rig_2x5060ti() -> Rig {
    let gpu = |width: u8, display: bool| Gpu {
        name: "NVIDIA GeForce RTX 5060 Ti".to_string(),
        vram_mb: 16384,
        pcie_gen: 5,
        pcie_width: width,
        power_limit_w: 180,
        power_default_limit_w: 180,
        pcie_gen_current: None,
        pcie_width_current: None,
        vram_used_mb: None,
        drives_display: display,
        power_min_limit_w: None,
        power_max_limit_w: None,
        clock_mem_max_mhz: None,
        clock_sm_max_mhz: None,
        temp_c: None,
        clock_limits: Vec::new(),
        vendor: None,
    };
    Rig {
        gpus: vec![gpu(8, true), gpu(4, false)],
        cpu: Cpu { name: "test cpu".to_string(), cores: 8, threads: 16 },
        ram_gb: 31.0,
        os: "linux".to_string(),
        driver: None,
        installed_engines: vec![],
        kernel: None,
        disk_free_gb: None,
        ram_speed_mts: Some(5600),
        measured: None,
        cuda_runtimes: vec![],
        vulkan_loader: false,
        ram_modules: vec![],
        ram_channels: None,
        notes: Vec::new(),
        other_gpus: Vec::new(),
        cpu_state: None,
    }
}

fn find<'a>(list: &'a [ListEntry], hf_id: &str) -> Option<&'a ListEntry> {
    list.iter().find(|e| e.hf_id == hf_id)
}

fn quant_rank(q: &str) -> u32 {
    ["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
        .iter()
        .position(|x| *x == q)
        .map_or(0, |p| p as u32)
}

#[test]
fn fit_pieces_for_two_gpu_rig() {
    // Qwen3-32B Q4_K_M must be feasible only with layer split on 2x16 GB.
    let (models, _) = catalogs();
    let m = models["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["hf_id"] == "Qwen/Qwen3-32B")
        .expect("Qwen/Qwen3-32B in catalog");
    let arch = ModelArch::from_catalog_json(m).unwrap();
    let bytes = m["gguf"]["quants"]["Q4_K_M"]["bytes"].as_u64().unwrap();
    let devices: Vec<Device> = (0..2)
        .map(|i| Device {
            name: format!("gpu{i}"),
            vram_mb: 16384,
            bandwidth_gbs: 448.0,
            drives_display: i == 0,
        })
        .collect();
    let host = Host { ram_gb: 31.0, ram_bandwidth_gbs: Some(89.6) };
    let file = ModelFile { quant: "Q4_K_M".into(), bytes };
    let res = fit(&arch, &file, &devices, &host, &FitOptions::default());
    assert_eq!(res.first().map(|r| r.mode), Some(PMode::LayerSplit));
}

#[test]
fn list_contract_without_pack() {
    let (models, gpus) = catalogs();
    let rig = rig_2x5060ti();
    let total_mb: u32 = rig.gpus.iter().map(|g| g.vram_mb).sum();
    let list = build_list(&rig, &models, &gpus, None, &ListOpts::default());
    assert!(!list.is_empty());

    let q8 = find(&list, "Qwen/Qwen3-8B").expect("Qwen3-8B listed");
    assert_eq!(q8.mode, Mode::OneGpu);
    assert!(quant_rank(&q8.quant) >= quant_rank("Q4_K_M"), "got {}", q8.quant);

    let q32 = find(&list, "Qwen/Qwen3-32B").expect("Qwen3-32B listed");
    assert_eq!(q32.mode, Mode::LayerSplit);

    if let Some(l70) = find(&list, "meta-llama/Llama-3.3-70B-Instruct") {
        assert_eq!(l70.mode, Mode::PartialOffload);
    }

    for e in &list {
        let used = e.vram.weights_mb + e.vram.kv_mb + e.vram.overhead_mb;
        assert!(used <= total_mb, "{} uses {used} MB of {total_mb}", e.model);
        assert!(matches!(e.speed.prose.tier, Tier::Rough | Tier::Unknown), "{}", e.model);
        assert!(e.speed.json.tok_s.is_none() && e.speed.code.tok_s.is_none());
    }
}

#[test]
#[ignore = "needs data/pack/pack-v1.1.json (gitignored); run with --ignored --nocapture"]
fn list_with_real_pack() {
    let (models, gpus) = catalogs();
    let rig = rig_2x5060ti();
    let pack = AnyPack::load(format!("{}/../../data/pack/pack-v1.1.json", env!("CARGO_MANIFEST_DIR")))
        .expect("pack-v1.1.json present");
    // The GpuSpec comes from the catalog, as rig-list builds it for each rig GPU.
    let rig_gpu = &rig.gpus[0];
    let cat = rig_list::gpu_entry(&rig_gpu.name, rig_gpu.vram_mb, &gpus).expect("rig GPU in gpus.json");
    let spec = GpuSpec { name: rig_gpu.name.clone(), vendor: cat.vendor.clone(), bandwidth_gbs: Some(cat.bandwidth_gbs) };
    let list = build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default());
    println!("{} entries", list.len());
    for (i, e) in list.iter().take(10).enumerate() {
        println!(
            "{:2}. {} {} {} | {:.1} GB | ctx {} | {:?} | prose {:?} {:?} {:?} | {}",
            i + 1,
            e.model,
            e.quant,
            e.params,
            e.file_size_gb,
            e.context.recommended,
            e.mode,
            e.speed.prose.tok_s.map(|t| (t * 10.0).round() / 10.0),
            e.speed.prose.tier,
            e.speed.prose.interval.map(|i| (i.low, i.high)),
            e.sources.last().cloned().unwrap_or_default(),
        );
    }
    assert!(!list.is_empty());
    // Regression units: a 3.56 GiB file at the reference depth (bucket 0) on RTX 5060 Ti is
    // about the measured llama 7B Q4_0 speed (94.7 tok/s), and speed falls with size.
    let at = |gib: f64| {
        pack.query(&Query {
            gpu: "RTX 5060 Ti".into(),
            backend: "CUDA".into(),
            // An unseen model id, so the cell lookup misses and the regression answers.
            model_family: "probe".into(),
            params_b: 7.7,
            model_bytes: (gib * 1024f64.powi(3)) as u64,
            quant: "Q4_0".into(),
            test_kind: "tg".into(),
            depth: None,
            fa: Some(true),
            tokens: None,
        }, &Gate::default(), Some(&spec))
        .expect("regression answers for 5060 Ti")
        .tps
    };
    let t7b = at(3.56);
    assert!((85.0..=100.0).contains(&t7b), "7B regression {t7b}");
    let sizes = [3.56, 5.0, 8.0, 16.0, 25.05, 40.0];
    let speeds: Vec<f64> = sizes.iter().map(|g| at(*g)).collect();
    assert!(speeds.windows(2).all(|w| w[1] < w[0]), "not monotone: {speeds:?}");

    // Real-pack speeds of the models the brief names.
    let q32 = find(&list, "Qwen/Qwen3-32B").expect("Qwen3-32B listed");
    assert!(q32.speed.prose.tok_s.unwrap() < 17.0, "{:?}", q32.speed.prose);
    let moe = find(&list, "Qwen/Qwen3.6-35B-A3B").expect("MoE listed");
    assert_eq!(moe.speed.prose.tier, Tier::Rough);
}

#[test]
fn speeds_without_pack_respect_split_moe_and_roofline() {
    let (models, gpus) = catalogs();
    let rig = rig_2x5060ti();
    let list = build_list(&rig, &models, &gpus, None, &ListOpts::default());

    // 26.9 GB dense on two 448 GB/s cards: one stream reads every byte, so <= 0.85 x 448 / 27 GB.
    let q32 = find(&list, "Qwen/Qwen3-32B").expect("Qwen3-32B listed");
    assert_eq!(q32.mode, Mode::LayerSplit);
    let tps32 = q32.speed.prose.tok_s.expect("speed");
    assert!(tps32 < 17.0, "Qwen3-32B {} split at {tps32} tok/s", q32.quant);

    let q8 = find(&list, "Qwen/Qwen3-8B").expect("Qwen3-8B listed");
    assert_eq!(q8.mode, Mode::OneGpu);

    // MoE: no regression, rough at 0.45 efficiency, below the roofline.
    let moe = find(&list, "Qwen/Qwen3.6-35B-A3B").expect("Qwen3.6-35B-A3B listed");
    assert_eq!(moe.speed.prose.tier, Tier::Rough);
    assert!(moe.sources.iter().any(|s| s.contains("MoE: rough until pack v1")), "{:?}", moe.sources);
    assert!(moe.speed.prose.tok_s.is_some_and(|t| t > 0.0));
}

#[test]
fn speed_figures_are_finite_and_non_negative_without_pack() {
    let (models, gpus) = catalogs();
    let rig = rig_2x5060ti();
    let list = build_list(&rig, &models, &gpus, None, &ListOpts::default());
    for e in &list {
        if let Some(t) = e.speed.prose.tok_s {
            assert!(t.is_finite() && t >= 0.0, "{} {t}", e.model);
        }
    }
}

#[test]
fn gemma3_27b_prefers_q4_or_better_over_one_gpu_q3() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let g = find(&list, "google/gemma-3-27b-it").expect("gemma-3-27b-it listed");
    assert!(quant_rank(&g.quant) >= 1, "picked {} {:?}", g.quant, g.mode);
    assert!(matches!(g.mode, Mode::OneGpu | Mode::LayerSplit), "picked {} {:?}", g.quant, g.mode);
    // One-GPU Q3 options still appear as alternatives.
    assert!(g.alternatives.iter().any(|a| a.quant == "Q3_K_M" && a.mode == Mode::OneGpu));
}

#[test]
fn qwen3_14b_picks_one_gpu_at_q6_or_q5_with_alternatives() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let q14 = find(&list, "Qwen/Qwen3-14B").expect("Qwen3-14B listed");
    assert_eq!(q14.mode, Mode::OneGpu, "picked {} {:?}", q14.quant, q14.mode);
    assert!(matches!(q14.quant.as_str(), "Q6_K" | "Q5_K_M"), "quant {}", q14.quant);
    assert!(q14.context.recommended >= 8192);
    assert!(!q14.alternatives.is_empty(), "no alternatives for Qwen3-14B");
    assert!(q14.alternatives.iter().all(|a| a.quant != q14.quant));
    assert!(q14.alternatives.iter().any(|a| a.quant == "Q8_0"), "Q8_0 should be listed as fitting");
}

#[test]
fn list_names_have_no_owner_and_keep_the_full_hf_id() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    assert!(list.iter().all(|e| !e.model.contains('/')), "owner left in a model name");
    let q14 = find(&list, "Qwen/Qwen3-14B").expect("Qwen3-14B listed");
    assert_eq!(q14.model, "Qwen3-14B");
    assert_eq!(q14.hf_id, "Qwen/Qwen3-14B");
    assert_eq!(rig_list::short_name("Qwen/Qwen3-14B"), "Qwen3-14B");
    assert_eq!(rig_list::short_name("Qwen3-14B"), "Qwen3-14B");
}

/// The synthetic v1 mini-pack from rig-pack's parity fixture (its `pack` object).
fn mini_v1_pack() -> AnyPack {
    let fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v1.json")).unwrap();
    AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("v1 mini-pack loads")
}

#[test]
fn v1_pack_gives_near_for_a_seen_gpu() {
    let pack = mini_v1_pack();
    assert_eq!(pack.version(), "v1");
    let spec = GpuSpec {
        name: "NVIDIA GeForce RTX 5060 Ti".into(),
        vendor: "nvidia".into(),
        bandwidth_gbs: Some(448.0),
    };
    // An unseen model family, so no measured cell answers; the physics path does.
    let est = pack
        .query(
            &Query {
                gpu: "RTX 5060 Ti".into(),
                backend: "CUDA".into(),
                model_family: "probe".into(),
                params_b: 7.0,
                model_bytes: 3_822_520_893,
                quant: "Q4_0".into(),
                test_kind: "tg".into(),
                depth: Some(0),
                fa: Some(true),
                tokens: None,
            },
            &Gate::default(),
            Some(&spec),
        )
        .expect("v1 answers for a seen GPU");
    assert_eq!(est.tier, AnyTier::Near, "{est:?}");
    assert!(est.tps > 0.0 && est.low <= est.tps && est.tps <= est.high, "{est:?}");
}

fn mini_v11_pack() -> AnyPack {
    let fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v11.json")).unwrap();
    AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("v1.1 mini-pack loads")
}

#[test]
fn v11_input_maps_catalog_config_to_arch_and_moe_flag() {
    let (models, _) = catalogs();
    let entry = |id: &str| {
        models["models"].as_array().unwrap().iter().find(|m| m["hf_id"] == id).expect("catalog entry").clone()
    };
    let moe = rig_list::v11_input(&entry("Qwen/Qwen3-30B-A3B"));
    assert!(moe.moe);
    assert_eq!(moe.type_k, None);
    assert_eq!(moe.type_v, None);
    let arch = moe.arch.expect("arch");
    assert_eq!(arch.num_experts, Some(128.0));
    assert_eq!(arch.num_experts_per_tok, Some(8.0));
    assert_eq!(arch.num_hidden_layers, Some(48.0));
    assert_eq!(arch.num_key_value_heads, Some(4.0));
    assert_eq!(arch.head_dim, Some(128.0));
    assert_eq!(arch.active_params_b, Some(3.0));
    let dense = rig_list::v11_input(&entry("Qwen/Qwen3-8B"));
    assert!(!dense.moe);
    assert_eq!(dense.arch.expect("arch").num_experts, None);
}

#[test]
fn v11_pack_gives_near_for_a_seen_dense_gpu_and_rough_for_moe() {
    let pack = mini_v11_pack();
    assert_eq!(pack.version(), "v1");
    let spec = GpuSpec {
        name: "NVIDIA GeForce RTX 5060 Ti".into(),
        vendor: "nvidia".into(),
        bandwidth_gbs: Some(448.0),
    };
    let query = |quant_bytes: u64| Query {
        gpu: "RTX 5060 Ti".into(),
        backend: "CUDA".into(),
        model_family: "probe".into(),
        params_b: 7.0,
        model_bytes: quant_bytes,
        quant: "Q4_0".into(),
        test_kind: "tg".into(),
        depth: Some(0),
        fa: Some(true),
        tokens: None,
    };
    let dense = pack
        .query_v11(&query(3_822_520_893), &V11Input::default(), &Gate::default(), Some(&spec))
        .expect("v1.1 answers a dense row for a seen GPU");
    assert_eq!(dense.tier, AnyTier::Near, "{dense:?}");
    assert!(dense.tps > 0.0 && dense.low <= dense.tps && dense.tps <= dense.high, "{dense:?}");

    let moe_input = V11Input { moe: true, ..V11Input::default() };
    let moe = pack
        .query_v11(&query(3_822_520_893), &moe_input, &Gate::default(), Some(&spec))
        .expect("v1.1 answers a MoE row");
    assert_eq!(moe.tier, AnyTier::Rough, "{moe:?}");
}

#[test]
fn near_single_card_figure_has_typical_range_and_run_count() {
    let (models, gpus) = catalogs();
    // The parity fixture predates `n_predicted` in the backtest; add it so the run count is known.
    let mut fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v11.json")).unwrap();
    for window in ["cv10", "logo"] {
        for column in ["v1", "v1_1"] {
            fixture["pack"]["backtest"][window]["all"][column]["n_predicted"] = serde_json::json!(1000);
        }
    }
    let pack = AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("mini-pack loads");
    let list = build_list(&rig_2x5060ti(), &models, &gpus, Some(&pack), &ListOpts::default());
    let dense = find(&list, "Qwen/Qwen3-8B").expect("Qwen3-8B listed");
    assert_eq!(dense.speed.prose.tier, Tier::Near, "{:?}", dense.sources);
    assert_eq!(dense.speed.prose.range_kind, RangeKind::Typical, "{:?}", dense.sources);
    assert!(dense.speed.prose.n_runs.is_some(), "{:?}", dense.sources);
}

#[test]
fn layer_split_figure_has_no_interval_and_guess_kind() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let q32 = find(&list, "Qwen/Qwen3-32B").expect("Qwen3-32B listed");
    assert_eq!(q32.mode, Mode::LayerSplit);
    assert!(q32.speed.prose.interval.is_none(), "{:?}", q32.sources);
    assert_eq!(q32.speed.prose.range_kind, RangeKind::Guess, "{:?}", q32.sources);
    assert_eq!(q32.speed.prose.tier, Tier::Rough, "{:?}", q32.sources);
}

#[test]
fn v11_pack_lists_moe_rough_and_dense_near_on_the_seen_card() {
    let (models, gpus) = catalogs();
    let pack = mini_v11_pack();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, Some(&pack), &ListOpts::default());
    let moe = find(&list, "Qwen/Qwen3-30B-A3B").expect("Qwen3-30B-A3B listed");
    assert_eq!(moe.speed.prose.tier, Tier::Rough, "{:?}", moe.sources);
    assert!(moe.sources.iter().any(|s| s.contains("pack v1.1 physics")), "{:?}", moe.sources);
    let dense = find(&list, "Qwen/Qwen3-8B").expect("Qwen3-8B listed");
    assert_eq!(dense.speed.prose.tier, Tier::Near, "{:?}", dense.sources);
}

#[test]
fn qwen3_8b_defaults_to_q6_k_one_gpu_with_q8_as_alternative() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let q8 = find(&list, "Qwen/Qwen3-8B").expect("Qwen3-8B listed");
    assert_eq!(q8.mode, Mode::OneGpu, "picked {} {:?}", q8.quant, q8.mode);
    assert_eq!(q8.quant, "Q6_K");
    assert!(q8.alternatives.iter().any(|a| a.quant == "Q8_0" && a.mode == Mode::OneGpu));
    assert!(q8.alternatives.iter().all(|a| a.quant != q8.quant));
}

#[test]
fn gemma3_27b_keeps_split_at_q6_k_or_below() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let g = find(&list, "google/gemma-3-27b-it").expect("gemma-3-27b-it listed");
    assert_eq!(g.mode, Mode::LayerSplit, "picked {} {:?}", g.quant, g.mode);
    assert!(quant_rank(&g.quant) <= quant_rank("Q6_K"), "picked {}", g.quant);
}

#[test]
fn qwen3_14b_keeps_one_gpu_q6_k() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    let q14 = find(&list, "Qwen/Qwen3-14B").expect("Qwen3-14B listed");
    assert_eq!(q14.mode, Mode::OneGpu, "picked {} {:?}", q14.quant, q14.mode);
    assert_eq!(q14.quant, "Q6_K");
}

/// Debug: for every catalog MoE model and each of its quants, ask the real v1.1 pack on one
/// RTX 5060 Ti at depth 0 and print the answer (or None) with the inputs that decide it.
#[test]
#[ignore = "needs data/pack/pack-v1.1.json (gitignored); run with --ignored --nocapture"]
fn moe_rows_come_from_real_v11_pack() {
    let (models, gpus) = catalogs();
    let pack = AnyPack::load(format!("{}/../../data/pack/pack-v1.1.json", env!("CARGO_MANIFEST_DIR")))
        .expect("pack-v1.1.json present");
    let gpu_name = "NVIDIA GeForce RTX 5060 Ti";
    let cat = rig_list::gpu_entry(gpu_name, 16384, &gpus).expect("5060 Ti in gpus.json");
    let spec = GpuSpec { name: gpu_name.into(), vendor: cat.vendor.clone(), bandwidth_gbs: Some(cat.bandwidth_gbs) };
    let mut none = Vec::new();
    for m in models["models"].as_array().unwrap() {
        let input = rig_list::v11_input(m);
        if !input.moe {
            continue;
        }
        let hf = m["hf_id"].as_str().unwrap();
        let arch = input.arch.clone().unwrap();
        let quants = m["gguf"]["quants"].as_object().unwrap();
        for (qname, qv) in quants {
            let q = Query {
                gpu: rig_pack::canon_gpu(gpu_name),
                backend: rig_list::backend_for(gpu_name).to_string(),
                model_family: m["family"].as_str().unwrap().to_lowercase(),
                params_b: arch.params_b.unwrap_or(0.0),
                model_bytes: qv["bytes"].as_u64().unwrap(),
                quant: qname.clone(),
                test_kind: "tg".into(),
                depth: Some(0),
                fa: Some(true),
                tokens: None,
            };
            let got = pack.query_v11(&q, &input, &Gate::default(), Some(&spec));
            println!(
                "{hf} {qname} moe={} experts={:?}/{:?} moe_bytes_file={:?} -> {:?}",
                input.moe,
                arch.num_experts_per_tok,
                arch.num_experts,
                arch.moe_bytes.as_ref().and_then(|b| b.file_bytes),
                got.as_ref().map(|e| (e.tps, e.tier, e.note.clone())),
            );
            if got.is_none() {
                none.push(format!("{hf} {qname}"));
            }
        }
    }
    println!("None from pack: {none:?}");
}

/// The mini v1.1 pack, with an `engine_factors` block carrying one tg row for `models`.
fn mini_v11_pack_with_engines(models: &[&str]) -> AnyPack {
    let mut fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v11.json")).unwrap();
    let point = |depth: u32, f: f64| serde_json::json!({"depth": depth, "factor": f, "min": f * 0.9, "max": f * 1.1, "n_models": 2});
    fixture["pack"]["engine_factors"] = serde_json::json!({
        "baseline": {"engine": "llama.cpp", "version": "b13335", "format": "q4_k_m"},
        "gpu_ids": ["nvidia-rtx-5060-ti-16gb"],
        "rows": [
            {"setup": "one_gpu", "kind": "dense", "engine": "vLLM", "version": "0.35.0", "format": "nvfp4", "models": models,
             "tg": [point(0, 0.5), point(8192, 0.25)],
             "pp512": {"factor": 1.5, "min": 1.2, "max": 1.8, "n_models": 2},
             "tg_drafting": [point(0, 0.75)]},
            {"setup": "one_gpu", "kind": "dense", "engine": "SGLang", "version": "0.5.0", "format": "awq", "models": models,
             "tg": [point(0, 0.8)], "pp512": {"factor": 1.0, "min": 0.9, "max": 1.1, "n_models": 2}}
        ]
    });
    AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("v1.1 pack with engine_factors loads")
}

fn one_gpu_rig(name: &str, vram_mb: u32) -> Rig {
    let mut rig = rig_2x5060ti();
    rig.gpus.truncate(1);
    rig.gpus[0].name = name.to_string();
    rig.gpus[0].vram_mb = vram_mb;
    rig
}

#[test]
fn engine_speeds_scale_the_q4_base_for_a_dense_one_gpu_model() {
    let (mut models, gpus) = catalogs();
    // Keep only Q4_K_M for the 14B, so the chosen quant is the base file itself.
    let m = models["models"].as_array_mut().unwrap().iter_mut().find(|m| m["hf_id"] == "Qwen/Qwen3-14B").unwrap();
    m["gguf"]["quants"].as_object_mut().unwrap().retain(|k, _| k == "Q4_K_M");
    let rig = one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 16384);
    let with = mini_v11_pack_with_engines(&["qwen3-14b"]);
    let plain = build_list(&rig, &models, &gpus, Some(&mini_v11_pack()), &ListOpts::default());
    let list = build_list(&rig, &models, &gpus, Some(&with), &ListOpts::default());
    let e = find(&list, "Qwen/Qwen3-14B").expect("14B listed");
    let base = find(&plain, "Qwen/Qwen3-14B").expect("14B listed without the key");
    assert_eq!(e.mode, Mode::OneGpu, "{e:?}");
    assert_eq!(e.quant, "Q4_K_M");
    // No existing number moves when the block is added.
    assert_eq!(e.speed, base.speed);
    assert!(base.engines.is_empty());
    // Sorted fastest first: SGLang (0.8 at depth 0) then vLLM (0.5 at depth 0).
    assert_eq!(e.engines.len(), 2, "{:?}", e.engines);
    assert_eq!(e.engines[0].engine, "SGLang");
    assert_eq!(e.engines[1].engine, "vLLM");
    let tg = f64::from(e.speed.prose.tok_s.unwrap());
    let iv = e.speed.prose.interval.expect("interval on the llama.cpp figure");
    // vLLM factor is 0.5 at depth 0 and 0.25 at 8192, linear between, clamped beyond; min and max
    // are 0.9x and 1.1x the factor at each point, so they interpolate the same way.
    let d = f64::from(e.context.recommended / 2);
    let f = 0.5 - 0.25 * (d / 8192.0).min(1.0);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * b.abs().max(1.0);
    let v = &e.engines[1];
    assert!(close(f64::from(v.tps), tg * f), "tps {} vs {}", v.tps, tg * f);
    assert!(close(f64::from(v.low.unwrap()), f64::from(iv.low) * 0.9 * f), "{v:?} vs {iv:?}");
    assert!(close(f64::from(v.high.unwrap()), f64::from(iv.high) * 1.1 * f), "{v:?} vs {iv:?}");
    assert!(close(f64::from(v.drafting_tps.unwrap()), tg * 0.75), "{v:?}");
    let sg = &e.engines[0];
    assert!(close(f64::from(sg.tps), tg * 0.8), "{sg:?}");
    assert!(sg.drafting_tps.is_none());
    let json = serde_json::to_value(e).unwrap();
    assert_eq!(json["engines"][1]["engine"], "vLLM");
    assert!(serde_json::to_value(base).unwrap().get("engines").is_none());
}

#[test]
fn engine_speeds_are_none_without_the_key_for_every_entry() {
    let (models, gpus) = catalogs();
    let rig = one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 16384);
    let list = build_list(&rig, &models, &gpus, Some(&mini_v11_pack()), &ListOpts::default());
    assert!(!list.is_empty());
    assert!(list.iter().all(|e| e.engines.is_empty()), "a pack without the key gives no engines");
}

#[test]
fn engine_speeds_gate_out_moe_offload_and_other_generations() {
    let (models, gpus) = catalogs();
    let pack = mini_v11_pack_with_engines(&["qwen3-14b", "qwen3-30b-a3b", "qwen3-8b", "gemma-3-27b-it"]);
    // MoE: the 30B-A3B row never gets engines, even with a matching row.
    let rig = one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 16384);
    let list = build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default());
    if let Some(moe) = find(&list, "Qwen/Qwen3-30B-A3B") {
        assert!(moe.engines.is_empty(), "MoE must not get engines: {moe:?}");
    }
    // gpt-oss has experts but no active parameter count in the catalog.
    assert!(find(&list, "openai/gpt-oss-20b").expect("gpt-oss-20b listed").engines.is_empty());
    // A dense model that the factors were not measured on gets them too.
    let other = mini_v11_pack_with_engines(&["qwen3.5-9b"]);
    let untested = build_list(&rig, &models, &gpus, Some(&other), &ListOpts::default());
    assert_eq!(find(&untested, "Qwen/Qwen3-14B").expect("14B listed").engines.len(), 2);
    // Every entry that gets engines is a dense one-GPU NVIDIA run.
    let with_engines = list.iter().filter(|e| !e.engines.is_empty()).count();
    assert!(with_engines > 0, "dense one-GPU NVIDIA entries should get engines");
    for e in list.iter().filter(|e| !e.engines.is_empty()) {
        assert_eq!(e.mode, Mode::OneGpu, "{}", e.hf_id);
        assert!(e.quant.eq_ignore_ascii_case("Q4_K_M") || e.engines.iter().all(|x| x.tps > 0.0), "{}", e.hf_id);
    }
    // Offload: an entry that does not run whole on the GPU gets no engines.
    let small = one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 4096);
    let list = build_list(&small, &models, &gpus, Some(&pack), &ListOpts::default());
    assert!(list.iter().filter(|e| e.mode != Mode::OneGpu).all(|e| e.engines.is_empty()));
    // An older NVIDIA generation gets none.
    let old = one_gpu_rig("NVIDIA GeForce RTX 3090", 24576);
    let list = build_list(&old, &models, &gpus, Some(&pack), &ListOpts::default());
    assert!(!list.is_empty() && list.iter().all(|e| e.engines.is_empty()), "another generation gets no engines");
    // AMD gets none.
    let amd = one_gpu_rig("AMD Radeon RX 7900 XTX", 24576);
    let list = build_list(&amd, &models, &gpus, Some(&pack), &ListOpts::default());
    assert!(list.iter().all(|e| e.engines.is_empty()), "non-NVIDIA gets no engines");
}

/// The same pack with rows for the other setups: each factor is unique, so a row in the wrong place shows.
fn pack_with_setups() -> AnyPack {
    let mut fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v11.json")).unwrap();
    let row = |setup: &str, kind: &str, split: Option<&str>| serde_json::json!({"setup": setup, "kind": kind, "split": split,
        "engine": format!("{setup}-{kind}"), "version": "1", "format": "x", "models": [],
        "tg": [{"depth": 0, "factor": 2.0, "min": 2.0, "max": 2.0, "n_models": 1}]});
    fixture["pack"]["engine_factors"] = serde_json::json!({
        "baseline": {"engine": "llama.cpp", "version": "b13335", "format": "q4_k_m"},
        "gpu_ids": ["nvidia-rtx-5060-ti-16gb"],
        "rows": [row("one_gpu", "dense", None), row("one_gpu", "moe", None), row("two_gpus", "dense", Some("tensor")),
                 row("two_gpus", "moe", Some("layer")), row("gpu_ram", "moe", None)]
    });
    AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("pack loads")
}

#[test]
fn engine_rows_follow_the_setup_and_the_model_kind() {
    let (models, gpus) = catalogs();
    let moe_ids: Vec<&str> = models["models"].as_array().unwrap().iter()
        .filter(|m| m["num_experts"].as_f64().is_some_and(|n| n > 1.0)).map(|m| m["hf_id"].as_str().unwrap()).collect();
    let pack = pack_with_setups();
    let mut seen = std::collections::BTreeSet::new();
    for rig in [rig_2x5060ti(), one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 16384)] {
        for e in build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default()) {
            let kind = if moe_ids.contains(&e.hf_id.as_str()) { "moe" } else { "dense" };
            let setup = match e.mode {
                Mode::OneGpu => "one_gpu",
                Mode::LayerSplit => "two_gpus",
                _ => "gpu_ram",
            };
            for s in &e.engines {
                assert_eq!(s.engine, format!("{setup}-{kind}"), "{}", e.hf_id);
                seen.insert(s.engine.clone());
            }
        }
    }
    // With most of the model in RAM there is no factor.
    let small = one_gpu_rig("NVIDIA GeForce RTX 5060 Ti", 8192);
    let list = build_list(&small, &models, &gpus, Some(&pack), &ListOpts::default());
    let big = list.iter().find(|e| e.hf_id == "Qwen/Qwen3-30B-A3B").expect("30B-A3B listed on 8 GB");
    assert!(big.mode == Mode::PartialOffload && big.engines.is_empty(), "{big:?}");
    for want in ["one_gpu-dense", "two_gpus-dense", "gpu_ram-moe"] {
        assert!(seen.contains(want), "no entry got {want}: {seen:?}");
    }
}

fn range_pack() -> AnyPack {
    let mut fixture: Value = serde_json::from_str(include_str!("../../rig-pack/tests/parity_v11.json")).unwrap();
    for window in ["cv10", "logo"] {
        for column in ["v1", "v1_1"] {
            fixture["pack"]["backtest"][window]["all"][column]["n_predicted"] = serde_json::json!(1000);
        }
    }
    AnyPack::from_slice(&serde_json::to_vec(&fixture["pack"]).unwrap()).expect("mini-pack loads")
}

fn capped_rig_2x5060ti() -> Rig {
    let mut rig = rig_2x5060ti();
    for g in &mut rig.gpus {
        g.power_limit_w = 150;
        g.clock_limits = vec!["sw_power_cap".to_string()];
    }
    rig
}

#[test]
fn capped_rig_widens_the_low_end_and_keeps_tok_s() {
    let (models, gpus) = catalogs();
    let pack = range_pack();
    let base = build_list(&rig_2x5060ti(), &models, &gpus, Some(&pack), &ListOpts::default());
    let capped = build_list(&capped_rig_2x5060ti(), &models, &gpus, Some(&pack), &ListOpts::default());
    let mut checked = 0;
    for b in &base {
        let Some(c) = find(&capped, &b.hf_id) else { continue };
        assert_eq!(b.speed.prose.tok_s, c.speed.prose.tok_s, "tok_s must not change for {}", b.hf_id);
        let (Some(bi), Some(ci)) = (b.speed.prose.interval, c.speed.prose.interval) else { continue };
        assert!((ci.low - bi.low * 0.85).abs() < 1e-3, "low end must be x0.85 for {}", b.hf_id);
        assert_eq!(ci.high, bi.high);
        assert!(c.adjustments.iter().any(|a| a.applied && a.effect == "range widened down 15%"));
        assert!(!b.adjustments.iter().any(|a| a.cause.contains("power limit")));
        checked += 1;
    }
    assert!(checked > 0, "no entry with a range to check");
}

#[test]
fn uncapped_rig_has_no_power_adjustment() {
    let (models, gpus) = catalogs();
    let list = build_list(&rig_2x5060ti(), &models, &gpus, None, &ListOpts::default());
    assert!(list.iter().all(|e| e.adjustments.iter().all(|a| !a.cause.contains("power limit"))));
    assert!(rig_list::rig_notes(&rig_2x5060ti()).iter().all(|n| !n.contains("GPU power")));
}

#[test]
fn capped_rig_gets_one_rig_note_line() {
    let notes = rig_list::rig_notes(&capped_rig_2x5060ti());
    assert_eq!(notes[0], "1 limit on this rig: GPU power 150/180 W");
}

#[test]
fn one_module_rig_halves_the_formula_ram_bandwidth() {
    let (models, gpus) = catalogs();
    let rig = rig_2x5060ti();
    let list = build_list(&rig, &models, &gpus, None, &ListOpts::default());
    let mut entry = list[0].clone();
    let module = RamModule { size_gb: 16.0, kind: "DDR5".to_string(), speed_mts: Some(5600), configured_mts: Some(5600), locator: "Controller0-DIMMA1".to_string() };
    let mut two = rig.clone();
    two.ram_modules = vec![module.clone(), RamModule { locator: "Controller1-DIMMB1".to_string(), ..module.clone() }];
    two.ram_channels = Some(2);
    let mut one = rig.clone();
    one.ram_modules = vec![module.clone()];
    one.ram_channels = Some(1);
    let ram_effect = |r: &Rig, e: &mut ListEntry| {
        rig_list::adjust::adjust_entry(r, e, &[], Mode::Cpu);
        e.adjustments.iter().find(|a| a.cause.starts_with("RAM")).expect("RAM adjustment").effect.clone()
    };
    assert_eq!(ram_effect(&two, &mut entry), "RAM bandwidth ~90 GB/s from speed x channels");
    assert_eq!(ram_effect(&one, &mut entry), "RAM bandwidth ~45 GB/s from speed x channels");
}

#[test]
fn backend_for_follows_the_vendor() {
    assert_eq!(rig_list::backend_for("AMD Radeon RX 7900 XTX"), "Vulkan");
    assert_eq!(rig_list::backend_for("NVIDIA GeForce RTX 5060 Ti"), "CUDA");
    assert_eq!(rig_list::backend_for("Apple M4 Max"), "Metal");
}

/// One AMD card with the vendor set, as the sysfs detector sets it.
fn amd_one_card(name: &str, vram_mb: u32) -> Rig {
    let mut rig = one_gpu_rig(name, vram_mb);
    rig.gpus[0].vendor = Some("amd".to_string());
    rig.vulkan_loader = true;
    rig
}

fn pack_from(path: &str, edit: impl FnOnce(&mut Value)) -> AnyPack {
    let mut v: Value = serde_json::from_str(&repo_file(path)).unwrap();
    edit(&mut v);
    AnyPack::from_slice(v.to_string().as_bytes()).unwrap()
}

#[test]
fn amd_card_gets_vulkan_speeds_and_its_own_entry() {
    let (models, gpus) = catalogs();
    let rig = amd_one_card("AMD Radeon RX 7900 XTX", 24560);
    let pack = pack_from("catalog/pack-v1.1.json", |_| {});
    let list = build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default());
    assert!(!list.is_empty());
    assert!(list.iter().any(|e| matches!(e.speed.prose.tier, Tier::Measured | Tier::Near)), "no Vulkan speed");
    for e in &list {
        assert!(!e.sources.iter().any(|s| s.contains("ROCm")), "{}: ROCm source", e.model);
        assert!(!format!("{:?}", e.speed).contains("ROCm"), "{}: ROCm speed", e.model);
    }
    // The pack answer comes from the amd|Vulkan vendor row: without it there is no pack answer.
    let no_mean = pack_from("catalog/pack-v1.1.json", |v| {
        v["vendor_api_means"].as_object_mut().unwrap().remove("amd|Vulkan");
    });
    let list2 = build_list(&rig, &models, &gpus, Some(&no_mean), &ListOpts::default());
    assert!(list2.iter().all(|e| !matches!(e.speed.prose.tier, Tier::Measured | Tier::Near)), "pack answer without amd|Vulkan");
}

#[test]
fn built_in_amd_graphics_does_not_change_the_list() {
    let (models, gpus) = catalogs();
    let pack = pack_from("catalog/pack-v1.1.json", |_| {});
    let mut none = one_gpu_rig("AMD Radeon 780M", 512);
    none.gpus.clear();
    none.other_gpus.push(OtherGpu {
        name: "AMD Radeon 780M".to_string(),
        reason: OTHER_INTEGRATED.to_string(),
        vram_mb: Some(512),
        shared_mb: Some(16384),
    });
    let mut without = none.clone();
    without.other_gpus.clear();
    let a = build_list(&none, &models, &gpus, Some(&pack), &ListOpts::default());
    let b = build_list(&without, &models, &gpus, Some(&pack), &ListOpts::default());
    assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
    let notes = rig_list::adjust::rig_notes(&none);
    assert!(notes.iter().any(|n| n.contains("not supported yet")), "{notes:?}");
}
