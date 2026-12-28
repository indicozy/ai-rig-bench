//! Local hardware and software detection (tech design section 3.2).
//!
//! Detection reads only what a normal user can read: `nvidia-smi` queries, `/proc`, `/etc/os-release`,
//! `df` on the home folder, version probes of engines on PATH, the amdgpu files under `/sys/class/drm`
//! (AMD cards only), and a TCP connect to ComfyUI's port.
//! Nothing is escalated, and serials, unique ids, GPU UUIDs, hostnames, user names and MAC addresses are
//! never read or queried. All IO goes through [`CommandRunner`] and [`SystemProbe`], so tests feed recorded outputs.

pub mod amd;
pub mod raw;
mod merge;
mod parse;

use merge::{merge_gpus, AmdCard};
use rig_types::{Cpu, CpuState, Gpu, InstalledEngine, OtherGpu, Rig, RamModule};
use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// Timeout for a version probe of an engine on PATH.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// `ollama list` talks to the server, so it gets a little more time.
pub const LIST_TIMEOUT: Duration = Duration::from_secs(2);
/// ComfyUI's default port, probed with a TCP connect only.
pub const COMFYUI_PORT: u16 = 8188;
/// Timeout for the ComfyUI TCP connect.
pub const COMFYUI_TIMEOUT: Duration = Duration::from_millis(200);

/// Arguments of the vLLM probe. `-P` keeps the current directory (and the script directory) off
/// sys.path, so a planted `importlib.py` or `vllm.py` in the user's folder cannot run.
/// User site-packages stay on the path, where vLLM is usually installed.
fn vllm_probe_args() -> [&'static str; 3] {
    [
        "-P",
        "-c",
        "import importlib.util, sys; \
         sys.exit(0 if importlib.util.find_spec('vllm') else 1)",
    ]
}

/// Runs a program and returns its stdout when it exits 0 within the timeout; None otherwise
/// (not installed, failed, or too slow). The child is killed on timeout.
pub trait CommandRunner {
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> Option<String>;
}

/// Reads of system state that are not commands.
pub trait SystemProbe {
    /// Contents of a file, when readable.
    fn read_file(&self, path: &str) -> Option<String>;
    /// True when something accepts a TCP connection on 127.0.0.1:`port` within `timeout`.
    fn port_open(&self, port: u16, timeout: Duration) -> bool;
    /// The home folder, when known.
    fn home_dir(&self) -> Option<String>;
    /// Entry names of a directory; empty when it cannot be read.
    fn list_dir(&self, _path: &str) -> Vec<String> {
        Vec::new()
    }
}

/// The name of an AMD card whose revision is not known: the one name the table gives its device,
/// or `AMD Radeon (1002:<dev> rev unknown)` when the table has more than one name for it.
fn name_without_revision(device: u16) -> String {
    let mut names: Vec<&str> = Vec::new();
    for rev in 0..=u8::MAX {
        let name = match amd::lookup_name(device, rev) {
            amd::NameHit::Exact(name) | amd::NameHit::OneNameForDevice(name) => name,
            amd::NameHit::Unknown => continue,
        };
        if !names.contains(&name) {
            names.push(name);
        }
    }
    match names.as_slice() {
        [only] => only.to_string(),
        _ => format!("AMD Radeon (1002:{device:04x} rev unknown)"),
    }
}

/// Something that can report the rig.
pub trait Detector {
    fn detect(&self) -> Rig;
}

/// The detector for Linux. `H` is the host: the real one ([`SystemHost`]) or a fixture.
pub struct LinuxDetector<H> {
    host: H,
}

impl<H: CommandRunner + SystemProbe> LinuxDetector<H> {
    pub fn new(host: H) -> Self {
        Self { host }
    }

    /// The GPUs used for the fit, the GPUs listed but not used, and the driver name.
    fn gpus(&self) -> (Vec<Gpu>, Vec<OtherGpu>, Option<String>) {
        let mut nvidia = Vec::new();
        let mut nvidia_driver = None;
        let out = self.host.run(
            "nvidia-smi",
            &[
                "--query-gpu",
                parse::NVIDIA_QUERY,
                "--format=csv,noheader,nounits",
            ],
            PROBE_TIMEOUT,
        );
        // No nvidia-smi output means no NVIDIA cards; the AMD cards are still read below.
        if let Some(text) = out {
            (nvidia, nvidia_driver) = parse::parse_nvidia_smi(&text);
            // The extra query is optional: a failure leaves the new GPU fields empty.
            let extra = self.host.run(
                "nvidia-smi",
                &[
                    "--query-gpu",
                    parse::NVIDIA_EXTRA_QUERY,
                    "--format=csv,noheader,nounits",
                ],
                PROBE_TIMEOUT,
            );
            if let Some(text) = extra {
                parse::apply_nvidia_extra(&mut nvidia, &parse::parse_nvidia_extra(&text));
            }
        }
        let (gpus, other) = merge_gpus(nvidia, self.amd_cards());
        let driver = if !gpus.is_empty() && gpus.iter().all(|g| g.vendor.as_deref() == Some("amd")) {
            Some("amdgpu".to_string())
        } else {
            nvidia_driver
        };
        (gpus, other, driver)
    }

    /// `cardN` names under /sys/class/drm (not connectors such as `card1-DP-1`), by number.
    fn drm_cards(&self) -> Vec<String> {
        let mut cards: Vec<(u32, String)> = self
            .host
            .list_dir("/sys/class/drm")
            .into_iter()
            .filter_map(|name| {
                let digits = name.strip_prefix("card")?;
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                Some((digits.parse().ok()?, name))
            })
            .collect();
        cards.sort();
        cards.into_iter().map(|(_, name)| name).collect()
    }

    /// The AMD cards driven by amdgpu, in card order.
    fn amd_cards(&self) -> Vec<AmdCard> {
        self.drm_cards()
            .iter()
            .filter_map(|card| self.amd_card(card))
            .collect()
    }

    /// Reads one card's sysfs files. Identifiers (serials, unique ids) are never read.
    fn amd_card(&self, card: &str) -> Option<AmdCard> {
        let dev = format!("/sys/class/drm/{card}/device");
        let file = |name: &str| self.host.read_file(&format!("{dev}/{name}"));
        let uevent = file("uevent")?;
        if amd::hex_id(&file("vendor")?) != Some(0x1002) || amd::uevent_driver(&uevent) != Some("amdgpu") {
            return None;
        }
        let device = file("device")
            .as_deref()
            .and_then(amd::hex_id)
            .or_else(|| amd::uevent_pci_id(&uevent).map(|(_, device)| device));
        let revision = file("revision").as_deref().and_then(amd::hex_rev);
        let name = match (device, revision) {
            (None, _) => "AMD Radeon GPU".to_string(),
            (Some(device), Some(rev)) => amd::display_name(device, rev),
            (Some(device), None) => name_without_revision(device),
        };

        // The first hwmon directory holds the power, temperature and the integrated marker.
        let mut hwmons: Vec<String> = self
            .host
            .list_dir(&format!("{dev}/hwmon"))
            .into_iter()
            .filter(|h| h.starts_with("hwmon"))
            .collect();
        hwmons.sort();
        let integrated = if hwmons.is_empty() {
            name.ends_with(" Graphics")
        } else {
            // Presence only: the driver refuses sensor reads while the GPU is runtime-suspended.
            hwmons
                .iter()
                .any(|h| self.host.list_dir(&format!("{dev}/hwmon/{h}")).iter().any(|f| f == "in1_input"))
        };
        let hw = |name: &str| {
            hwmons
                .first()
                .and_then(|h| self.host.read_file(&format!("{dev}/hwmon/{h}/{name}")))
        };
        let watts = |name: &str| hw(name).as_deref().and_then(amd::microwatts_to_w);
        // A min or max limit that reads 0 is not reported.
        let watts_reported = |name: &str| watts(name).filter(|&w| w > 0);

        // On a bridge, the link of the bridge's upstream port is what is shown.
        let on_bridge = self
            .host
            .read_file(&format!("{dev}/../vendor"))
            .as_deref()
            .and_then(amd::hex_id)
            == Some(0x1002)
            && matches!(
                self.host
                    .read_file(&format!("{dev}/../../vendor"))
                    .as_deref()
                    .and_then(amd::hex_id),
                Some(0x1002 | 0x1022)
            );
        let link = if on_bridge { format!("{dev}/../..") } else { dev.clone() };
        let link_file = |name: &str| self.host.read_file(&format!("{link}/{name}"));
        // The card's maximum is not the slot's: the port above may be older or narrower.
        let lower = |card: Option<u8>, port: Option<u8>| match (card, port) {
            (Some(c), Some(p)) => Some(c.min(p)),
            (c, _) => c,
        };
        let max_gen = lower(
            link_file("max_link_speed").as_deref().and_then(amd::link_gen),
            link_file("../max_link_speed").as_deref().and_then(amd::link_gen),
        );
        let cur_gen = link_file("current_link_speed").as_deref().and_then(amd::link_gen);
        let width = |name: &str| {
            link_file(name)
                .and_then(|s| amd::clean(&s).parse::<u8>().ok())
                // The kernel prints 0 or 255 for an unknown width.
                .filter(|w| (1..=32).contains(w))
        };
        let max_width = lower(width("max_link_width"), width("../max_link_width"));
        let cur_width = width("current_link_width");

        let vram_mb = file("mem_info_vram_total")
            .as_deref()
            .and_then(amd::bytes_to_mb)
            .filter(|&mb| mb > 0);
        let shared_mb = file("mem_info_gtt_total").as_deref().and_then(amd::bytes_to_mb);
        let vram_used_mb = file("mem_info_vram_used").as_deref().and_then(amd::bytes_to_mb);
        let drives_display = self
            .host
            .list_dir("/sys/class/drm")
            .iter()
            .filter(|n| n.starts_with(&format!("{card}-")))
            .any(|n| {
                self.host
                    .read_file(&format!("/sys/class/drm/{n}/status"))
                    .is_some_and(|s| amd::clean(&s) == "connected")
            });

        let gpu = Gpu {
            name,
            vram_mb: vram_mb.unwrap_or(0),
            pcie_gen: max_gen.or(cur_gen).unwrap_or(0),
            pcie_width: parse::effective_width(max_width, cur_width),
            power_limit_w: watts("power1_cap").unwrap_or(0),
            power_default_limit_w: watts("power1_cap_default").unwrap_or(0),
            pcie_gen_current: cur_gen,
            pcie_width_current: cur_width,
            vram_used_mb,
            drives_display,
            power_min_limit_w: watts_reported("power1_cap_min"),
            power_max_limit_w: watts_reported("power1_cap_max"),
            clock_mem_max_mhz: None,
            clock_sm_max_mhz: None,
            temp_c: hw("temp1_input").as_deref().and_then(amd::millideg_to_c),
            clock_limits: Vec::new(),
            vendor: Some("amd".to_string()),
        };
        Some(AmdCard {
            gpu,
            integrated,
            vram_mb,
            shared_mb,
        })
    }

    fn ram_modules(&self) -> Vec<RamModule> {
        self.host
            .read_file("/run/udev/data/+dmi:id")
            .map(|t| parse::parse_udev_memory(&t))
            .unwrap_or_default()
    }

    fn cpu_state(&self) -> Option<CpuState> {
        let read = |p: &str| self.host.read_file(p);
        let state = parse::parse_cpu_state(
            read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").as_deref(),
            read("/sys/devices/system/cpu/intel_pstate/no_turbo").as_deref(),
            read("/sys/devices/system/cpu/cpufreq/boost").as_deref(),
            read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").as_deref(),
            read("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw").as_deref(),
        );
        let known = state.governor.is_some()
            || state.turbo.is_some()
            || state.max_mhz.is_some()
            || state.power_limit_w.is_some();
        known.then_some(state)
    }

    fn cpu(&self) -> Cpu {
        self.host
            .read_file("/proc/cpuinfo")
            .and_then(|t| parse::parse_cpuinfo(&t))
            .unwrap_or_else(|| Cpu {
                name: "unknown".into(),
                cores: 0,
                threads: 0,
            })
    }

    fn ram_gb(&self) -> f32 {
        self.host
            .read_file("/proc/meminfo")
            .and_then(|t| parse::parse_meminfo_total_gb(&t))
            .unwrap_or(0.0)
    }

    fn os(&self) -> String {
        self.host
            .read_file("/etc/os-release")
            .and_then(|t| parse::parse_os_release(&t))
            .unwrap_or_else(|| std::env::consts::OS.to_string())
    }

    fn kernel(&self) -> Option<String> {
        self.host
            .read_file("/proc/sys/kernel/osrelease")
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
    }

    /// CUDA majors whose runtime libraries resolve, from `ldconfig -p` and from the library
    /// folders. Only Linux is probed; Windows CUDA assets ship with separate cudart packs (TODO).
    fn cuda_runtimes(&self) -> Vec<u32> {
        if std::env::consts::OS != "linux" {
            return Vec::new();
        }
        let mut names = self
            .host
            .run("/usr/sbin/ldconfig", &["-p"], PROBE_TIMEOUT)
            .map(|t| parse::parse_ldconfig(&t))
            .unwrap_or_default();
        for dir in self.library_dirs() {
            names.extend(self.host.list_dir(&dir));
        }
        parse::cuda_majors(&names)
    }

    /// libvulkan.so.1 from `ldconfig -p`, or from the library folders. Non-Linux hosts report
    /// true for now (TODO: check vulkan-1.dll on Windows).
    fn vulkan_loader(&self) -> bool {
        if std::env::consts::OS != "linux" {
            return true;
        }
        let in_ldconfig = self
            .host
            .run("/usr/sbin/ldconfig", &["-p"], PROBE_TIMEOUT)
            .is_some_and(|t| parse::parse_ldconfig(&t).iter().any(|n| n == "libvulkan.so.1"));
        in_ldconfig
            || self
                .library_dirs()
                .iter()
                .any(|d| self.host.list_dir(d).iter().any(|n| n == "libvulkan.so.1"))
    }

    /// Folders that hold the system libraries, and the CUDA toolkit folders under /usr/local.
    fn library_dirs(&self) -> Vec<String> {
        let mut dirs: Vec<String> = ["/usr/lib64", "/usr/lib", "/usr/lib/x86_64-linux-gnu"]
            .iter()
            .map(|d| d.to_string())
            .collect();
        for cuda in self
            .host
            .list_dir("/usr/local")
            .into_iter()
            .filter(|n| n.starts_with("cuda"))
        {
            let root = format!("/usr/local/{cuda}");
            dirs.push(format!("{root}/lib64"));
            let targets = format!("{root}/targets");
            for t in self.host.list_dir(&targets) {
                dirs.push(format!("{targets}/{t}/lib"));
            }
        }
        dirs
    }

    fn disk_free_gb(&self) -> Option<f32> {
        let home = self.host.home_dir()?;
        let out = self.host.run("df", &["-Pk", &home], PROBE_TIMEOUT)?;
        parse::parse_df_free_gb(&out)
    }

    fn engines(&self) -> Vec<InstalledEngine> {
        let mut engines = Vec::new();

        if let Some(out) = self.host.run("ollama", &["--version"], PROBE_TIMEOUT) {
            let models = self
                .host
                .run("ollama", &["list"], LIST_TIMEOUT)
                .map(|t| parse::parse_ollama_list(&t))
                .unwrap_or_default();
            engines.push(InstalledEngine {
                name: "Ollama".into(),
                version: parse::parse_ollama_version(&out),
                models,
            });
        }

        let llama = ["llama-server", "llama-cli"]
            .iter()
            .find_map(|bin| self.host.run(bin, &["--version"], PROBE_TIMEOUT));
        if let Some(out) = llama {
            engines.push(InstalledEngine {
                name: "llama.cpp".into(),
                version: parse::parse_llama_version(&out),
                models: Vec::new(),
            });
        }

        if let Some(out) = self.host.run("lms", &["version"], PROBE_TIMEOUT) {
            engines.push(InstalledEngine {
                name: "LM Studio".into(),
                version: out
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .map(str::to_string),
                models: Vec::new(),
            });
        }

        if self.host.port_open(COMFYUI_PORT, COMFYUI_TIMEOUT) {
            engines.push(InstalledEngine {
                name: "ComfyUI".into(),
                version: None,
                models: Vec::new(),
            });
        }

        // Asks for the spec only: importing vLLM would take far longer than the probe allows.
        if self
            .host
            .run("python3", &vllm_probe_args(), PROBE_TIMEOUT)
            .is_some()
        {
            engines.push(InstalledEngine {
                name: "vLLM".into(),
                version: None,
                models: Vec::new(),
            });
        }

        engines
    }
}

impl<H: CommandRunner + SystemProbe> Detector for LinuxDetector<H> {
    fn detect(&self) -> Rig {
        let (gpus, other_gpus, driver) = self.gpus();
        let ram_modules = self.ram_modules();
        // Configured speed is what the bus runs at: the slowest populated module sets it.
        let ram_speed_mts = ram_modules.iter().filter_map(|m| m.configured_mts).min();
        let ram_channels = ram_channel_count(&ram_modules);
        Rig {
            gpus,
            cpu: self.cpu(),
            ram_gb: self.ram_gb(),
            os: self.os(),
            driver,
            installed_engines: self.engines(),
            kernel: self.kernel(),
            disk_free_gb: self.disk_free_gb(),
            // None when the udev database has no memory table (never escalated for it).
            ram_speed_mts,
            measured: None,
            cuda_runtimes: self.cuda_runtimes(),
            vulkan_loader: self.vulkan_loader(),
            ram_modules,
            ram_channels,
            cpu_state: self.cpu_state(),
            notes: Vec::new(),
            other_gpus,
        }
    }
}

/// The real host: spawns processes, reads `/proc` and `/etc`, connects to localhost.
pub struct SystemHost;

impl CommandRunner for SystemHost {
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> Option<String> {
        // Run from the root so a probe never picks up files from the user's current folder.
        let mut child = Command::new(program)
            .args(args)
            .current_dir("/")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let mut stdout = child.stdout.take()?;
        let reader = thread::spawn(move || {
            let mut text = String::new();
            let _ = stdout.read_to_string(&mut text);
            text
        });
        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(5)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                Err(_) => return None,
            }
        };
        let text = reader.join().ok()?;
        status.success().then_some(text)
    }
}

impl SystemProbe for SystemHost {
    fn read_file(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }

    fn port_open(&self, port: u16, timeout: Duration) -> bool {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        std::net::TcpStream::connect_timeout(&addr, timeout).is_ok()
    }

    fn home_dir(&self) -> Option<String> {
        std::env::var("HOME").ok().filter(|h| !h.is_empty())
    }

    fn list_dir(&self, path: &str) -> Vec<String> {
        std::fs::read_dir(path)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Detects the rig on this machine.
pub fn detect() -> Rig {
    LinuxDetector::new(SystemHost).detect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Records every command it is asked to run; answers nothing.
    #[derive(Default)]
    struct Recording {
        calls: RefCell<Vec<(String, Vec<String>)>>,
    }

    impl CommandRunner for Recording {
        fn run(&self, program: &str, args: &[&str], _timeout: Duration) -> Option<String> {
            self.calls.borrow_mut().push((
                program.to_string(),
                args.iter().map(|a| a.to_string()).collect(),
            ));
            None
        }
    }

    impl SystemProbe for Recording {
        fn read_file(&self, _path: &str) -> Option<String> {
            None
        }
        fn port_open(&self, _port: u16, _timeout: Duration) -> bool {
            false
        }
        fn home_dir(&self) -> Option<String> {
            None
        }
    }

    #[test]
    fn vllm_probe_runs_python_in_safe_path_mode() {
        let host = Recording::default();
        let detector = LinuxDetector::new(host);
        let _ = detector.detect();
        let calls = detector.host.calls.borrow();
        let (_, argv) = calls
            .iter()
            .find(|(program, _)| program == "python3")
            .expect("vLLM probe ran");
        assert_eq!(argv[0], "-P", "argv: {argv:?}");
        assert_eq!(argv[1], "-c");
        assert!(argv[2].contains("find_spec('vllm')"));
    }
}

/// Memory channels from the slot names: each distinct channel letter (`DIMMA1`, `DIMMB1`, or
/// `ChannelA-DIMM0`) is one channel. Without letters, min(populated modules, 2). None = no modules.
fn ram_channel_count(modules: &[rig_types::RamModule]) -> Option<u8> {
    if modules.is_empty() {
        return None;
    }
    let mut letters = std::collections::BTreeSet::new();
    for m in modules {
        let loc = m.locator.as_str();
        for key in ["DIMM", "Channel"] {
            if let Some(pos) = loc.find(key) {
                if let Some(c) = loc[pos + key.len()..].chars().next().filter(|c| c.is_ascii_alphabetic()) {
                    letters.insert(c.to_ascii_uppercase());
                }
            }
        }
    }
    Some(if letters.is_empty() { modules.len().min(2) as u8 } else { letters.len() as u8 })
}

#[cfg(test)]
mod name_without_revision_tests {
    use super::name_without_revision;

    #[test]
    fn one_table_name_is_used_when_the_device_has_one() {
        assert_eq!(name_without_revision(0x679a), "AMD Radeon HD 7900 Series");
    }

    #[test]
    fn unknown_device_gets_the_rev_unknown_form() {
        let name = name_without_revision(0xffff);
        assert_eq!(name, "AMD Radeon (1002:ffff rev unknown)");
        assert!(name.starts_with("AMD Radeon (1002:"));
    }
}

#[cfg(test)]
mod amd_card_tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Synthetic /sys files; `listed` names appear in their folder but cannot be read.
    struct Files {
        read: BTreeMap<&'static str, &'static str>,
        listed: Vec<&'static str>,
    }

    impl CommandRunner for Files {
        fn run(&self, _: &str, _: &[&str], _: Duration) -> Option<String> {
            None
        }
    }

    impl SystemProbe for Files {
        fn read_file(&self, path: &str) -> Option<String> {
            self.read.get(path.strip_prefix("/sys/class/drm/")?).map(|v| format!("{v}\n"))
        }
        fn port_open(&self, _: u16, _: Duration) -> bool {
            false
        }
        fn home_dir(&self) -> Option<String> {
            None
        }
        fn list_dir(&self, path: &str) -> Vec<String> {
            let prefix = format!("{path}/");
            let mut names: Vec<String> = self
                .read
                .keys()
                .chain(self.listed.iter())
                .filter_map(|f| format!("/sys/class/drm/{f}").strip_prefix(&prefix).map(str::to_string))
                .filter_map(|rest| rest.split('/').next().map(str::to_string))
                .collect();
            names.sort();
            names.dedup();
            names
        }
    }

    fn card(extra: &[(&'static str, &'static str)], listed: &[&'static str]) -> AmdCard {
        let mut read = BTreeMap::from([
            ("card0/device/vendor", "0x1002"),
            ("card0/device/uevent", "DRIVER=amdgpu\nPCI_ID=1002:744C"),
            ("card0/device/revision", "0xc8"),
            ("card0/device/mem_info_vram_total", "25753026560"),
            ("card0/device/max_link_speed", "16.0 GT/s PCIe"),
            ("card0/device/max_link_width", "16"),
            ("card0/device/hwmon/hwmon3/name", "amdgpu"),
        ]);
        read.extend(extra.iter().copied());
        let detector = LinuxDetector::new(Files { read, listed: listed.to_vec() });
        detector.amd_cards().remove(0)
    }

    #[test]
    fn a_sleeping_apu_is_still_integrated() {
        assert!(card(&[], &["card0/device/hwmon/hwmon3/in1_input"]).integrated);
        assert!(!card(&[], &["card0/device/hwmon/hwmon3/freq2_input"]).integrated);
    }

    #[test]
    fn the_port_above_limits_generation_and_width() {
        let alone = card(&[], &[]).gpu;
        assert_eq!((alone.pcie_gen, alone.pcie_width), (4, 16));
        let old_slot = card(
            &[("card0/device/../max_link_speed", "8.0 GT/s PCIe"), ("card0/device/../max_link_width", "4")],
            &[],
        )
        .gpu;
        assert_eq!((old_slot.pcie_gen, old_slot.pcie_width), (3, 4));
        let unknown = card(
            &[("card0/device/../max_link_speed", "Unknown"), ("card0/device/../max_link_width", "255")],
            &[],
        )
        .gpu;
        assert_eq!((unknown.pcie_gen, unknown.pcie_width), (4, 16));
    }

    #[test]
    fn behind_the_on_card_switch_the_slot_port_is_two_levels_up() {
        let gpu = card(
            &[
                ("card0/device/../vendor", "0x1002"),
                ("card0/device/../max_link_speed", "2.5 GT/s PCIe"),
                ("card0/device/../../vendor", "0x1002"),
                ("card0/device/../../max_link_speed", "16.0 GT/s PCIe"),
                ("card0/device/../../max_link_width", "16"),
                ("card0/device/../../../max_link_speed", "8.0 GT/s PCIe"),
                ("card0/device/../../../max_link_width", "8"),
            ],
            &[],
        )
        .gpu;
        assert_eq!((gpu.pcie_gen, gpu.pcie_width), (3, 8));
    }
}
