//! Each fixture folder is a recorded (or synthetic) snapshot of one machine's command and file
//! outputs. A missing file means the command failed or is not installed.

use rig_detect::{CommandRunner, Detector, LinuxDetector, SystemProbe};
use rig_types::Rig;
use std::path::PathBuf;
use std::time::Duration;

struct FixtureHost {
    dir: PathBuf,
}

impl FixtureHost {
    fn new(name: &str) -> Self {
        Self {
            dir: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures")
                .join(name),
        }
    }

    fn file(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.dir.join(name)).ok()
    }
}

impl CommandRunner for FixtureHost {
    fn run(&self, program: &str, args: &[&str], _timeout: Duration) -> Option<String> {
        let name = match (program, args.first().copied()) {
            ("nvidia-smi", _) if args.iter().any(|a| a.contains("clocks.max.memory")) => {
                "nvidia-smi-extra.out"
            }
            ("nvidia-smi", _) => "nvidia-smi.out",
            ("ollama", Some("--version")) => "ollama-version.out",
            ("ollama", Some("list")) => "ollama-list.out",
            ("llama-server", Some("--version")) => "llama-server-version.out",
            ("llama-cli", Some("--version")) => "llama-cli-version.out",
            ("lms", Some("version")) => "lms-version.out",
            ("python3", _) => "python3-vllm.out",
            ("df", _) => "df.out",
            ("/usr/sbin/ldconfig", _) => "ldconfig-p.out",
            _ => return None,
        };
        self.file(name)
    }
}

impl SystemProbe for FixtureHost {
    fn read_file(&self, path: &str) -> Option<String> {
        let name = match path {
            "/proc/cpuinfo" => "proc-cpuinfo.out",
            "/proc/meminfo" => "proc-meminfo.out",
            "/etc/os-release" => "os-release.out",
            "/proc/sys/kernel/osrelease" => "osrelease.out",
            "/run/udev/data/+dmi:id" => "udev-dmi.out",
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor" => "cpu-governor.out",
            "/sys/devices/system/cpu/intel_pstate/no_turbo" => "cpu-no-turbo.out",
            "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq" => "cpu-max-freq.out",
            "/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw" => "cpu-rapl.out",
            p if p.starts_with("/sys/") => return self.file(&sys_file(p)),
            _ => return None,
        };
        self.file(name)
    }

    fn list_dir(&self, path: &str) -> Vec<String> {
        if !path.starts_with("/sys/") {
            return Vec::new();
        }
        let Ok(entries) = std::fs::read_dir(self.dir.join(sys_file(path))) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn port_open(&self, port: u16, _timeout: Duration) -> bool {
        self.file("ports.txt")
            .is_some_and(|t| t.lines().any(|l| l.trim() == port.to_string()))
    }

    fn home_dir(&self) -> Option<String> {
        Some("/home/user".to_string())
    }
}

/// Maps an absolute `/sys/...` path to its place under a fixture folder: `sys/...`, with every
/// `..` segment stored as `_up` (the parent folder of a sysfs device is not a folder name on disk).
fn sys_file(path: &str) -> String {
    path.trim_start_matches('/')
        .split('/')
        .map(|s| if s == ".." { "_up" } else { s })
        .collect::<Vec<_>>()
        .join("/")
}

fn detect(name: &str) -> Rig {
    LinuxDetector::new(FixtureHost::new(name)).detect()
}

fn engine<'a>(rig: &'a Rig, name: &str) -> Option<&'a rig_types::InstalledEngine> {
    rig.installed_engines.iter().find(|e| e.name == name)
}

#[test]
fn linux_nvidia_2gpu_matches_recorded_machine() {
    let rig = detect("linux-nvidia-2gpu");

    assert_eq!(rig.gpus.len(), 2);
    // This machine: CUDA 13 runtime libraries and libvulkan.so.1, no CUDA 12.
    assert_eq!(rig.cuda_runtimes, vec![13]);
    assert!(rig.vulkan_loader);
    for gpu in &rig.gpus {
        assert_eq!(gpu.name, "NVIDIA GeForce RTX 5060 Ti");
        assert_eq!(gpu.vram_mb, 16311);
        assert_eq!(gpu.power_limit_w, 150);
        assert_eq!(gpu.power_default_limit_w, 180);
        assert_eq!(gpu.pcie_gen, 4);
    }
    // GPU 0 drives the display, Gen4 x8. GPU 1 sits in an electrically x4 slot (trained max x16
    // is not reachable), so its effective width is x4; the current gen drops at idle.
    let (g0, g1) = (&rig.gpus[0], &rig.gpus[1]);
    assert!(g0.drives_display);
    assert!(!g1.drives_display);
    assert_eq!((g0.pcie_gen, g0.pcie_width), (4, 8));
    assert_eq!(
        (g0.pcie_gen_current, g0.pcie_width_current),
        (Some(1), Some(8))
    );
    assert_eq!((g1.pcie_gen, g1.pcie_width), (4, 4));
    assert_eq!(
        (g1.pcie_gen_current, g1.pcie_width_current),
        (Some(1), Some(4))
    );
    assert_eq!((g0.vram_used_mb, g1.vram_used_mb), (Some(451), Some(3)));
    assert_eq!(rig.driver.as_deref(), Some("620.73.04"));

    assert_eq!(rig.cpu.name, "12th Gen Intel(R) Core(TM) i7-12700K");
    assert_eq!(rig.cpu.cores, 12);
    assert_eq!(rig.cpu.threads, 20);
    assert!((rig.ram_gb - 31.0).abs() < 0.5, "ram_gb = {}", rig.ram_gb);
    // Speed and modules come from the udev memory table; the empty fourth slot is not listed.
    assert_eq!(rig.ram_speed_mts, Some(2933));
    let sizes: Vec<f32> = rig.ram_modules.iter().map(|m| m.size_gb).collect();
    assert_eq!(sizes, vec![16.0, 32.0, 16.0]);
    assert_eq!(rig.ram_modules[0].kind, "DDR4");
    assert_eq!(rig.ram_modules[0].locator, "Controller0-DIMMA1");
    assert_eq!(rig.ram_channels, Some(2));

    // Limits and clock maxima come from the extra query; the active reason is listed.
    assert_eq!(g0.power_min_limit_w, Some(150));
    assert_eq!(g0.power_max_limit_w, Some(190));
    assert_eq!(g0.clock_mem_max_mhz, Some(14001));
    assert_eq!(g0.clock_sm_max_mhz, Some(3180));
    assert_eq!(g0.temp_c, Some(40));
    assert!(g0.clock_limits.is_empty());
    assert_eq!(g1.power_max_limit_w, Some(216));
    assert_eq!(g1.clock_limits, vec!["sw_power_cap".to_string()]);

    let cpu_state = rig.cpu_state.as_ref().expect("cpu state");
    assert_eq!(cpu_state.governor.as_deref(), Some("powersave"));
    assert_eq!(cpu_state.turbo, Some(false));
    assert_eq!(cpu_state.max_mhz, Some(5000));
    assert_eq!(cpu_state.power_limit_w, Some(110));

    assert_eq!(rig.os, "Fedora Linux 44 (Forty Four)");
    assert_eq!(rig.kernel.as_deref(), Some("7.3.5-200.fc44.x86_64"));
    let free = rig.disk_free_gb.expect("disk free");
    assert!((free - 296.3).abs() < 0.5, "disk_free_gb = {free}");

    // Ollama is installed but its server is down, so the model list is empty.
    let ollama = engine(&rig, "Ollama").expect("ollama installed");
    assert_eq!(ollama.version.as_deref(), Some("0.40.15"));
    assert!(ollama.models.is_empty());
    assert!(engine(&rig, "llama.cpp").is_none());
    assert!(engine(&rig, "ComfyUI").is_none());
    assert!(engine(&rig, "vLLM").is_none());
    assert_eq!(rig.installed_engines.len(), 1);
}

#[test]
fn linux_laptop_1gpu() {
    let rig = detect("linux-laptop-1gpu");

    assert_eq!(rig.gpus.len(), 1);
    let gpu = &rig.gpus[0];
    assert_eq!(gpu.name, "NVIDIA GeForce RTX 4060 Laptop GPU");
    assert_eq!(gpu.vram_mb, 8188);
    assert_eq!(gpu.vram_used_mb, Some(412));
    assert!(gpu.drives_display);
    // The laptop reports no power limit: 0 means not reported.
    assert_eq!(gpu.power_limit_w, 0);
    assert_eq!(gpu.power_default_limit_w, 0);
    assert_eq!((gpu.pcie_gen, gpu.pcie_width), (4, 8));
    // No udev memory table, no extra query and no sysfs CPU files here: the new fields stay empty.
    assert_eq!(rig.ram_speed_mts, None);
    assert!(rig.ram_modules.is_empty());
    assert_eq!(rig.ram_channels, None);
    assert!(rig.cpu_state.is_none());
    assert_eq!(gpu.power_min_limit_w, None);
    assert_eq!(gpu.clock_mem_max_mhz, None);
    assert!(gpu.clock_limits.is_empty());
    assert_eq!(
        (gpu.pcie_gen_current, gpu.pcie_width_current),
        (Some(1), Some(8))
    );
    assert_eq!(rig.driver.as_deref(), Some("575.64.05"));

    assert_eq!(rig.cpu.name, "13th Gen Intel(R) Core(TM) i7-13700H");
    assert_eq!(rig.cpu.cores, 14);
    assert_eq!(rig.cpu.threads, 20);
    assert!((rig.ram_gb - 15.15).abs() < 0.05, "ram_gb = {}", rig.ram_gb);

    assert_eq!(rig.os, "Ubuntu 24.04.1 LTS");
    assert_eq!(rig.kernel.as_deref(), Some("6.8.0-45-generic"));

    let ollama = engine(&rig, "Ollama").expect("ollama installed");
    assert_eq!(ollama.version.as_deref(), Some("0.5.7"));
    assert_eq!(ollama.models, vec!["llama3.2:3b", "qwen2.5-coder:7b"]);
    let llama = engine(&rig, "llama.cpp").expect("llama-server installed");
    assert_eq!(llama.version.as_deref(), Some("4567 (abc1234)"));
    assert_eq!(rig.installed_engines.len(), 2);
}

#[test]
fn linux_no_nvidia() {
    let rig = detect("linux-no-nvidia");

    assert!(rig.gpus.is_empty());
    assert_eq!(rig.driver, None);
    assert_eq!(rig.cpu.name, "AMD Ryzen 5 5600G with Radeon Graphics");
    assert_eq!(rig.cpu.cores, 6);
    assert_eq!(rig.cpu.threads, 12);
    assert!((rig.ram_gb - 15.3).abs() < 0.05, "ram_gb = {}", rig.ram_gb);
    assert_eq!(rig.os, "Debian GNU/Linux 12 (bookworm)");
    assert_eq!(rig.kernel.as_deref(), Some("6.1.0-37-amd64"));

    // ComfyUI answers on its port; no other engine is present.
    let names: Vec<&str> = rig
        .installed_engines
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert_eq!(names, vec!["ComfyUI"]);
    assert_eq!(rig.installed_engines[0].version, None);
}

#[test]
fn rig_json_carries_no_identifiers() {
    for name in [
        "linux-nvidia-2gpu",
        "linux-laptop-1gpu",
        "linux-no-nvidia",
        "amd-rx5700xt",
        "amd-rx6900xt",
        "amd-rx7900xtx",
        "amd-apu-phoenix",
        "amd-no-meminfo",
        "amd-bridge-display",
        "nvidia-amd-igpu",
    ] {
        let json = serde_json::to_string(&detect(name)).unwrap();
        assert!(!json.contains("GPU-"), "{name}: GPU UUID leaked");
        assert!(!json.contains("/home/"), "{name}: home path leaked");
        assert!(!json.contains("0000:"), "{name}: PCI address leaked");
    }
}

#[test]
fn amd_rx5700xt_sysfs_reads_from_fixture() {
    let host = FixtureHost::new("amd-rx5700xt");
    let vendor = host.read_file("/sys/class/drm/card1/device/vendor");
    assert_eq!(vendor.as_deref().map(str::trim), Some("0x1002"));
    assert!(host.list_dir("/sys/class/drm").iter().any(|n| n == "card1"));
}

/// The fields the AMD fixtures pin, read from their sysfs files.
#[allow(clippy::too_many_arguments)]
fn assert_amd_card(
    rig: &Rig,
    name: &str,
    vram_mb: u32,
    vram_used_mb: Option<u32>,
    power: (u32, u32),
    min_max: (Option<u32>, Option<u32>),
    pcie: (u8, u8),
    temp_c: Option<u32>,
    drives_display: bool,
) {
    assert_eq!(rig.gpus.len(), 1, "one AMD GPU expected");
    let g = &rig.gpus[0];
    assert_eq!(g.name, name);
    assert_eq!(g.vendor.as_deref(), Some("amd"));
    assert_eq!(g.vram_mb, vram_mb);
    assert_eq!(g.vram_used_mb, vram_used_mb);
    assert_eq!((g.power_limit_w, g.power_default_limit_w), power);
    assert_eq!((g.power_min_limit_w, g.power_max_limit_w), min_max);
    assert_eq!((g.pcie_gen, g.pcie_width), pcie);
    assert_eq!(g.temp_c, temp_c);
    assert_eq!(g.drives_display, drives_display);
    assert_eq!(rig.driver.as_deref(), Some("amdgpu"));
    assert!(rig.other_gpus.is_empty());
    assert!(g.clock_limits.is_empty());
}

#[test]
fn amd_rx5700xt_card() {
    let rig = detect("amd-rx5700xt");
    assert_amd_card(
        &rig,
        "AMD Radeon RX 5700 XT",
        8176,
        Some(1640),
        (194, 220),
        (Some(110), Some(330)),
        (4, 16),
        Some(37),
        false,
    );
    assert_eq!(rig.gpus[0].pcie_gen_current, Some(4));
    assert_eq!(rig.gpus[0].pcie_width_current, Some(16));
}

#[test]
fn amd_rx6900xt_card() {
    // The device id comes from the uevent PCI_ID; its min limit file reads 0, so min is None.
    let rig = detect("amd-rx6900xt");
    assert_amd_card(
        &rig,
        "AMD Radeon RX 6900 XT",
        16368,
        Some(637),
        (289, 289),
        (None, Some(332)),
        (4, 16),
        Some(56),
        false,
    );
}

#[test]
fn amd_rx7900xtx_card() {
    // No device file and no used-VRAM file, and only the current link speed is readable.
    let rig = detect("amd-rx7900xtx");
    assert_amd_card(
        &rig,
        "AMD Radeon RX 7900 XTX",
        24560,
        None,
        (290, 290),
        (Some(261), Some(333)),
        (4, 16),
        Some(53),
        false,
    );
    assert_eq!(rig.gpus[0].pcie_gen_current, Some(4));
    assert_eq!(rig.gpus[0].pcie_width_current, Some(16));
}

#[test]
fn amd_bridge_display_card() {
    // The link is read from the bridge above the card: x8 there, and a connected DP-1 display.
    let rig = detect("amd-bridge-display");
    assert_amd_card(
        &rig,
        "AMD Radeon RX 5700 XT",
        8176,
        Some(1640),
        (194, 220),
        (Some(110), Some(330)),
        (4, 8),
        Some(37),
        true,
    );
    assert_eq!(rig.gpus[0].pcie_width_current, Some(8));
}

#[test]
fn amd_apu_phoenix_is_integrated_and_listed() {
    let rig = detect("amd-apu-phoenix");
    assert!(rig.gpus.is_empty());
    assert_eq!(rig.driver, None);
    assert_eq!(
        rig.other_gpus,
        vec![rig_types::OtherGpu {
            name: "AMD Radeon 780M Graphics".to_string(),
            reason: rig_types::OTHER_INTEGRATED.to_string(),
            vram_mb: Some(4096),
            shared_mb: Some(29977),
        }]
    );
}

#[test]
fn amd_no_meminfo_is_listed_without_memory() {
    // No revision file: the table has one row for 679a, so its one name is used.
    let rig = detect("amd-no-meminfo");
    assert!(rig.gpus.is_empty());
    assert_eq!(rig.driver, None);
    assert_eq!(
        rig.other_gpus,
        vec![rig_types::OtherGpu {
            name: "AMD Radeon HD 7900 Series".to_string(),
            reason: rig_types::OTHER_NO_MEMORY.to_string(),
            vram_mb: None,
            shared_mb: None,
        }]
    );
}

#[test]
fn nvidia_with_amd_igpu_matches_nvidia_only_rig() {
    // The AMD iGPU is dropped when NVIDIA cards are present, so the rig is the same as without it.
    assert_eq!(detect("nvidia-amd-igpu"), detect("linux-nvidia-2gpu"));
}
