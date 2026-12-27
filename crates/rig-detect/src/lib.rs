//! Local hardware and software detection (tech design section 3.2).
//!
//! Detection reads only what a normal user can read: `nvidia-smi` queries, `/proc`, `/etc/os-release`,
//! `df` on the home folder, version probes of engines on PATH, and a TCP connect to ComfyUI's port.
//! Nothing is escalated, and serials, GPU UUIDs, hostnames, user names and MAC addresses are never
//! queried. All IO goes through [`CommandRunner`] and [`SystemProbe`], so tests feed recorded outputs.

mod parse;

use rig_types::{Cpu, CpuState, Gpu, InstalledEngine, Rig, RamModule};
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

    fn gpus(&self) -> (Vec<Gpu>, Option<String>) {
        let out = self.host.run(
            "nvidia-smi",
            &[
                "--query-gpu",
                parse::NVIDIA_QUERY,
                "--format=csv,noheader,nounits",
            ],
            PROBE_TIMEOUT,
        );
        let (mut gpus, driver) = match out {
            Some(text) => parse::parse_nvidia_smi(&text),
            None => return (Vec::new(), None),
        };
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
            parse::apply_nvidia_extra(&mut gpus, &parse::parse_nvidia_extra(&text));
        }
        (gpus, driver)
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
        let (gpus, driver) = self.gpus();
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
