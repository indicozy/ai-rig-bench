//! The whole chain for an AMD PC, without AMD hardware: published sysfs files -> rig -> list -> install plan.
//! CPU, RAM and OS files come from the `linux-no-nvidia` fixture; the ldconfig line is synthetic.

use rig_detect::{CommandRunner, Detector, LinuxDetector, SystemProbe};
use rig_list::ListOpts;
use rig_tui::app::{App, Screen};
use rig_types::{ListDocument, Mode, RangeKind, Rig, LIST_SCHEMA};
use std::path::PathBuf;
use std::time::Duration;

struct AmdHost {
    dir: PathBuf,
    vulkan: bool,
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../rig-detect/fixtures").join(name)
}

impl AmdHost {
    fn sys(&self, path: &str) -> Option<PathBuf> {
        path.starts_with("/sys/class/drm").then(|| self.dir.join(path.trim_start_matches('/').replace("/..", "/_up")))
    }
}

impl CommandRunner for AmdHost {
    fn run(&self, program: &str, _: &[&str], _: Duration) -> Option<String> {
        (program == "/usr/sbin/ldconfig" && self.vulkan)
            .then(|| "\tlibvulkan.so.1 (libc6,x86-64) => /usr/lib64/libvulkan.so.1\n".to_string())
    }
}

impl SystemProbe for AmdHost {
    fn read_file(&self, path: &str) -> Option<String> {
        let file = match path {
            "/proc/cpuinfo" => fixture("linux-no-nvidia").join("proc-cpuinfo.out"),
            "/proc/meminfo" => fixture("linux-no-nvidia").join("proc-meminfo.out"),
            "/etc/os-release" => fixture("linux-no-nvidia").join("os-release.out"),
            p => self.sys(p)?,
        };
        std::fs::read_to_string(file).ok()
    }
    fn list_dir(&self, path: &str) -> Vec<String> {
        let Some(entries) = self.sys(path).and_then(|p| std::fs::read_dir(p).ok()) else { return Vec::new() };
        entries.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect()
    }
    fn port_open(&self, _: u16, _: Duration) -> bool {
        false
    }
    fn home_dir(&self) -> Option<String> {
        None
    }
}

fn catalog(file: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../catalog").join(file)).unwrap()
}

fn document(name: &str, vulkan: bool) -> ListDocument {
    document_for(LinuxDetector::new(AmdHost { dir: fixture(name), vulkan }).detect())
}

fn document_for(mut rig: Rig) -> ListDocument {
    let pack = rig_pack::AnyPack::load(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../catalog/pack-v1.1.json"),
    )
    .unwrap();
    let models = serde_json::from_str(&catalog("models.json")).unwrap();
    let gpus = serde_json::from_str(&catalog("gpus.json")).unwrap();
    let entries = rig_list::build_list(&rig, &models, &gpus, Some(&pack), &ListOpts::default());
    rig.notes = rig_list::rig_notes(&rig);
    ListDocument { schema: LIST_SCHEMA.to_string(), rig, entries }
}

#[test]
fn an_rx_7900_xtx_gets_a_list_with_speeds_and_a_vulkan_plan() {
    let doc = document("amd-rx7900xtx", true);
    assert_eq!(doc.rig.gpus[0].name, "AMD Radeon RX 7900 XTX");
    assert_eq!(doc.rig.notes, Vec::<String>::new());
    assert!(doc.entries.len() >= 20, "{} entries", doc.entries.len());
    for e in &doc.entries {
        println!(
            "{:<40} {:<8} {:?} {:?} {:?} {:?}",
            e.model, e.quant, e.mode, e.speed.prose.tok_s, e.speed.prose.tier, e.speed.prose.range_kind
        );
    }
    let one_gpu: Vec<_> = doc.entries.iter().filter(|e| e.mode == Mode::OneGpu).collect();
    assert!(!one_gpu.is_empty());
    assert!(one_gpu.iter().all(|e| e.speed.prose.tok_s.is_some()), "a one-GPU entry has no speed");
    assert!(one_gpu.iter().any(|e| e.speed.prose.range_kind != RangeKind::Guess), "every speed is a guess");

    // One owner's Q6_K run that spilled into RAM (7 tok/s) must not pull the other quants down.
    let gemma = one_gpu.iter().find(|e| e.model == "gemma-3-27b-it").unwrap();
    assert!(gemma.speed.prose.tok_s.unwrap() > 20.0, "{:?}", gemma.speed.prose);

    let e = one_gpu.iter().find(|e| e.artifact.is_some()).unwrap();
    let plan = rig_tui::plan::build(&doc, e).unwrap();
    let text = format!("{plan:?}");
    println!("{}", plan.backend_note);
    assert!(text.contains("-vulkan/"), "{text}");
    assert!(text.contains("--split-mode none --main-gpu 0"), "{text}");
    assert!(!text.contains("GGML_VK_VISIBLE_DEVICES") && !text.contains("CUDA_"), "{text}");
}

#[test]
fn without_the_vulkan_loader_the_list_says_so_and_the_plan_stops() {
    let doc = document("amd-rx7900xtx", false);
    assert!(doc.rig.notes.iter().any(|n| n.contains("libvulkan.so.1 not found")), "{:?}", doc.rig.notes);
    let e = doc.entries.iter().find(|e| e.artifact.is_some()).unwrap();
    assert!(rig_tui::plan::build(&doc, e).unwrap_err().contains("libvulkan.so.1"));
}

#[test]
fn a_built_in_gpu_alone_is_named_and_not_used() {
    let doc = document("amd-apu-phoenix", true);
    assert!(doc.rig.gpus.is_empty());
    assert!(doc.rig.notes.iter().any(|n| n.contains("780M") && n.contains("not supported yet")), "{:?}", doc.rig.notes);
}

/// A card the name table knows but the catalog cannot tell apart (RX Vega 56 or 64): real memory, no speeds.
#[test]
fn a_card_without_a_catalog_entry_fits_models_but_shows_no_speed() {
    let mut rig = document("amd-rx7900xtx", true).rig;
    rig.gpus[0].name = "AMD Radeon RX Vega".to_string();
    rig.gpus[0].vram_mb = 8176;
    let doc = document_for(rig);
    assert!(!doc.entries.is_empty());
    for e in &doc.entries {
        assert_eq!(e.speed.prose.tok_s, None, "{} {:?}", e.model, e.speed.prose);
    }
}

#[test]
fn two_amd_cards_split_and_different_cards_warn() {
    let mut rig = document("amd-rx7900xtx", true).rig;
    rig.gpus.push(rig.gpus[0].clone());
    let same = document_for(rig.clone());
    assert!(same.rig.notes.is_empty(), "{:?}", same.rig.notes);
    let split = same.entries.iter().find(|e| e.mode == Mode::LayerSplit && e.artifact.is_some()).expect("a split entry");
    let text = format!("{:?}", rig_tui::plan::build(&same, split).unwrap());
    assert!(text.contains("--split-mode layer --tensor-split 1,1") && !text.contains("GGML_VK_VISIBLE_DEVICES"), "{text}");

    rig.gpus[1].name = "AMD Radeon RX 7800 XT".to_string();
    rig.gpus[1].vram_mb = 16368;
    let mixed = document_for(rig.clone());
    assert!(mixed.rig.notes.iter().any(|n| n.contains("two different AMD cards")), "{:?}", mixed.rig.notes);
    // Cards of different sizes: no fixed ratio, llama.cpp splits by free memory.
    let split = mixed.entries.iter().find(|e| e.mode == Mode::LayerSplit && e.artifact.is_some()).expect("a split entry");
    let text = format!("{:?}", rig_tui::plan::build(&mixed, split).unwrap());
    assert!(text.contains("--split-mode layer") && !text.contains("--tensor-split"), "{text}");
    assert!(split.speed.prose.tok_s.is_some());

    // One card without speed data: the pair shows no speed.
    rig.gpus[1].name = "AMD Radeon (1002:ffff)".to_string();
    let unknown = document_for(rig);
    let splits: Vec<_> = unknown.entries.iter().filter(|e| e.mode == Mode::LayerSplit).collect();
    assert!(!splits.is_empty());
    for e in splits {
        assert_eq!(e.speed.prose.tok_s, None, "{}", e.model);
    }
}

/// Screens an AMD owner sees. Print them with `-- --nocapture`.
#[test]
fn screens_name_the_amd_card() {
    let show = |fixture: &str, screen: Screen, overlay: bool| {
        let mut app = App::new(document(fixture, true));
        app.overlay = overlay.then_some(rig_tui::Overlay::Rig);
        let text = rig_tui::snapshot_app(app, screen, None, 120, 36, false).unwrap();
        println!("{text}");
        text
    };
    let list = show("amd-rx7900xtx", Screen::List, false);
    assert!(list.contains("RX 7900 XTX") && !list.contains("NVIDIA"), "{list}");
    let rig = show("amd-rx7900xtx", Screen::List, true);
    assert!(rig.contains("RX 7900 XTX") && !rig.contains("NVIDIA"), "{rig}");
    show("amd-rx7900xtx", Screen::Detail, false);
    let install = show("amd-rx7900xtx", Screen::InstallPlan, false);
    assert!(install.contains("vulkan"), "{install}");
    let apu = show("amd-apu-phoenix", Screen::List, false);
    assert!(apu.contains("no supported GPU found"), "{apu}");
    let apu_rig = show("amd-apu-phoenix", Screen::List, true);
    assert!(apu_rig.contains("780M"), "{apu_rig}");
}
