//! Pure parsers for the text outputs the detector reads. No IO here: every function takes the
//! recorded text, so the fixtures under `fixtures/` exercise the same code as the real machine.

use rig_types::{Cpu, CpuState, Gpu, RamModule};
use std::collections::{BTreeMap, BTreeSet};

/// The `nvidia-smi --query-gpu` field list, in the order the parser expects.
pub const NVIDIA_QUERY: &str = "index,name,memory.total,memory.used,driver_version,\
pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current,\
power.limit,power.default_limit,display_active";

const NVIDIA_FIELDS: usize = 12;

/// Second `nvidia-smi` query: limits, maximum clocks, temperature and the active clock-limit
/// reasons. Only max values and reason flags are read, never `clocks.current.*` (idle cards report
/// low values, which show the load state). Kept apart from [`NVIDIA_QUERY`] so a driver that
/// rejects one of these fields does not break base detection.
pub const NVIDIA_EXTRA_QUERY: &str = "index,power.min_limit,power.max_limit,clocks.max.memory,\
clocks.max.sm,temperature.gpu,clocks_event_reasons.sw_power_cap,\
clocks_event_reasons.applications_clocks_setting,clocks_event_reasons.sw_thermal_slowdown,\
clocks_event_reasons.hw_slowdown";

const NVIDIA_EXTRA_FIELDS: usize = 10;

/// The fields of [`NVIDIA_EXTRA_QUERY`] for one GPU, keyed by the nvidia-smi index.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuExtra {
    pub index: u32,
    pub power_min_limit_w: Option<u32>,
    pub power_max_limit_w: Option<u32>,
    pub clock_mem_max_mhz: Option<u32>,
    pub clock_sm_max_mhz: Option<u32>,
    pub temp_c: Option<u32>,
    pub clock_limits: Vec<String>,
}

/// Parses `nvidia-smi --query-gpu=NVIDIA_EXTRA_QUERY --format=csv,noheader,nounits`, sorted by index.
pub fn parse_nvidia_extra(csv: &str) -> Vec<GpuExtra> {
    const REASONS: [&str; 4] = [
        "sw_power_cap",
        "applications_clocks_setting",
        "sw_thermal_slowdown",
        "hw_slowdown",
    ];
    let mut out: Vec<GpuExtra> = csv
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            if f.len() != NVIDIA_EXTRA_FIELDS {
                return None;
            }
            let clock_limits = REASONS
                .iter()
                .zip(&f[6..])
                .filter(|(_, v)| v.eq_ignore_ascii_case("active"))
                .map(|(name, _)| name.to_string())
                .collect();
            Some(GpuExtra {
                index: num::<u32>(f[0])?,
                power_min_limit_w: watts(f[1]),
                power_max_limit_w: watts(f[2]),
                clock_mem_max_mhz: num::<u32>(f[3]),
                clock_sm_max_mhz: num::<u32>(f[4]),
                // Printed with decimals on some drivers (40.17): round like watts.
                temp_c: watts(f[5]),
                clock_limits,
            })
        })
        .collect();
    out.sort_by_key(|e| e.index);
    out
}

/// Copies the extra fields onto the base GPUs. The base query has no index column and lists the
/// cards in index order, so the i-th base GPU takes the i-th extra row; a count mismatch leaves
/// the surplus GPUs without extra fields.
pub fn apply_nvidia_extra(gpus: &mut [Gpu], extra: &[GpuExtra]) {
    for (gpu, e) in gpus.iter_mut().zip(extra) {
        gpu.power_min_limit_w = e.power_min_limit_w;
        gpu.power_max_limit_w = e.power_max_limit_w;
        gpu.clock_mem_max_mhz = e.clock_mem_max_mhz;
        gpu.clock_sm_max_mhz = e.clock_sm_max_mhz;
        gpu.temp_c = e.temp_c;
        gpu.clock_limits = e.clock_limits.clone();
    }
}

/// Memory modules from the udev database (`/run/udev/data/+dmi:id`, readable without root). Lines
/// look like `E:MEMORY_DEVICE_<n>_<KEY>=<value>`. Slots without a size (empty) are skipped.
pub fn parse_udev_memory(text: &str) -> Vec<RamModule> {
    let mut slots: BTreeMap<u32, BTreeMap<&str, &str>> = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("E:MEMORY_DEVICE_") else {
            continue;
        };
        let Some((n, kv)) = rest.split_once('_') else {
            continue;
        };
        let (Ok(n), Some((key, value))) = (n.parse::<u32>(), kv.split_once('=')) else {
            continue;
        };
        slots.entry(n).or_default().insert(key, value);
    }
    slots
        .values()
        .filter_map(|kv| {
            let bytes = num::<u64>(kv.get("SIZE")?)?;
            if bytes == 0 {
                return None;
            }
            Some(RamModule {
                size_gb: (bytes as f64 / (1u64 << 30) as f64) as f32,
                kind: kv.get("TYPE").map_or("unknown", |t| *t).to_string(),
                speed_mts: kv.get("SPEED_MTS").and_then(|v| num(v)),
                configured_mts: kv.get("CONFIGURED_SPEED_MTS").and_then(|v| num(v)),
                locator: kv.get("LOCATOR").map_or("", |l| *l).to_string(),
            })
        })
        .collect()
}

/// CPU state from the sysfs texts (each None when its file is absent). `no_turbo` is the Intel
/// pstate switch (1 = turbo off); `boost` is the AMD cpufreq switch (1 = on). `max_khz` is
/// `cpuinfo_max_freq`, `rapl_uw` is the RAPL constraint 0 limit in microwatts.
pub fn parse_cpu_state(
    governor: Option<&str>,
    no_turbo: Option<&str>,
    boost: Option<&str>,
    max_khz: Option<&str>,
    rapl_uw: Option<&str>,
) -> CpuState {
    // sysfs files end in a newline, so every value is trimmed before it is read.
    fn trim(v: Option<&str>) -> Option<&str> {
        v.map(str::trim)
    }
    let (no_turbo, boost) = (trim(no_turbo), trim(boost));
    let (max_khz, rapl_uw) = (trim(max_khz), trim(rapl_uw));
    let turbo = match (no_turbo, boost) {
        (Some(v), _) => num::<u8>(v).map(|n| n == 0),
        (None, Some(v)) => num::<u8>(v).map(|n| n == 1),
        (None, None) => None,
    };
    CpuState {
        governor: governor.map(|g| g.trim().to_string()).filter(|g| !g.is_empty()),
        turbo,
        max_mhz: max_khz.and_then(num::<u32>).map(|k| k / 1000),
        power_limit_w: rapl_uw.and_then(num::<u64>).map(|uw| (uw / 1_000_000) as u32),
    }
}

/// Parses `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`.
/// Returns the GPUs and the driver version of the first one. Fields that read `[N/A]` or
/// `Not Supported` become None (or 0 for the non-optional capability fields).
pub fn parse_nvidia_smi(csv: &str) -> (Vec<Gpu>, Option<String>) {
    let mut driver = None;
    let mut gpus = Vec::new();
    for line in csv.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() != NVIDIA_FIELDS {
            continue;
        }
        if driver.is_none() && !f[4].is_empty() {
            driver = Some(f[4].to_string());
        }
        gpus.push(Gpu {
            power_min_limit_w: None,
            power_max_limit_w: None,
            clock_mem_max_mhz: None,
            clock_sm_max_mhz: None,
            temp_c: None,
            clock_limits: Vec::new(),
            vendor: None,
            name: f[1].to_string(),
            vram_mb: num::<u32>(f[2]).unwrap_or(0),
            pcie_gen: num::<u8>(f[5]).unwrap_or(0),
            pcie_width: effective_width(num::<u8>(f[6]), num::<u8>(f[8])),
            pcie_gen_current: num::<u8>(f[7]),
            pcie_width_current: num::<u8>(f[8]),
            power_limit_w: watts(f[9]).unwrap_or(0),
            power_default_limit_w: watts(f[10]).unwrap_or(0),
            vram_used_mb: num::<u32>(f[3]),
            drives_display: f[11].eq_ignore_ascii_case("enabled"),
        });
    }
    (gpus, driver)
}

/// The width the slot really runs: min(trained max, current). A link drops its width only
/// when it is down-trained; at idle the width normally stays. Current 0 or unknown falls back to max.
pub(crate) fn effective_width(max: Option<u8>, current: Option<u8>) -> u8 {
    match (max, current.filter(|&c| c > 0)) {
        (Some(m), Some(c)) => m.min(c),
        (Some(m), None) => m,
        (None, Some(c)) => c,
        (None, None) => 0,
    }
}

fn num<T: std::str::FromStr>(s: &str) -> Option<T> {
    s.parse().ok()
}

/// Watts from `150.00` (nvidia-smi prints floats even for whole numbers).
fn watts(s: &str) -> Option<u32> {
    s.parse::<f64>().ok().map(|v| v.round() as u32)
}

/// The value of the first `key : value` line of a `/proc`-style file.
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let (k, v) = line.split_once(':')?;
        (k.trim() == key).then(|| v.trim())
    })
}

/// CPU name, physical cores and logical threads from `/proc/cpuinfo`.
/// Cores = "cpu cores" per socket times the number of sockets (distinct "physical id").
pub fn parse_cpuinfo(text: &str) -> Option<Cpu> {
    let name = field(text, "model name")?.to_string();
    let threads = text
        .lines()
        .filter(|l| {
            l.split_once(':')
                .is_some_and(|(k, _)| k.trim() == "processor")
        })
        .count() as u32;
    let sockets: BTreeSet<&str> = text
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim() == "physical id").then(|| v.trim())
        })
        .collect();
    let sockets = sockets.len().max(1) as u32;
    let cores = field(text, "cpu cores")
        .and_then(|v| v.parse::<u32>().ok())
        .map(|per_socket| per_socket * sockets)
        .unwrap_or(threads);
    Some(Cpu {
        name,
        cores,
        threads,
    })
}

/// Total RAM in GB (GiB, two decimals) from `/proc/meminfo` `MemTotal`.
pub fn parse_meminfo_total_gb(text: &str) -> Option<f32> {
    let kb: f64 = field(text, "MemTotal")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let gb = kb / 1024.0 / 1024.0;
    Some((gb * 100.0).round() as f32 / 100.0)
}

/// `PRETTY_NAME` from `/etc/os-release`, or `NAME` and `VERSION_ID` when it is missing.
pub fn parse_os_release(text: &str) -> Option<String> {
    let unquote = |v: &str| v.trim().trim_matches('"').to_string();
    let get = |key: &str| {
        text.lines().find_map(|l| {
            let (k, v) = l.split_once('=')?;
            (k.trim() == key).then(|| unquote(v))
        })
    };
    if let Some(pretty) = get("PRETTY_NAME").filter(|s| !s.is_empty()) {
        return Some(pretty);
    }
    let name = get("NAME")?;
    Some(match get("VERSION_ID").filter(|s| !s.is_empty()) {
        Some(v) => format!("{name} {v}"),
        None => name,
    })
}

/// Free space in GB from `df -Pk <dir>` (POSIX format: the fourth column is "Available" in KB).
pub fn parse_df_free_gb(text: &str) -> Option<f32> {
    let line = text.lines().nth(1)?;
    let kb: f64 = line.split_whitespace().nth(3)?.parse().ok()?;
    let gb = kb / 1024.0 / 1024.0;
    Some((gb * 100.0).round() as f32 / 100.0)
}

/// Model names from `ollama list` (header line skipped; first column is the name).
pub fn parse_ollama_list(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .filter(|l| !l.trim_start().starts_with("NAME "))
        .filter_map(|l| l.split_whitespace().next().map(str::to_string))
        .collect()
}

/// The version from `ollama --version`. The text may carry warnings ("client version is 0.40.15");
/// the version is the first token that starts with a digit and has a dot.
pub fn parse_ollama_version(text: &str) -> Option<String> {
    text.split_whitespace()
        .map(|t| t.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.'))
        .find(|t| t.starts_with(|c: char| c.is_ascii_digit()) && t.contains('.'))
        .map(str::to_string)
}

/// The version from `llama-server --version` / `llama-cli --version`: the value after
/// `version:`, e.g. "4567 (abc1234)".
pub fn parse_llama_version(text: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == "version" && !v.trim().is_empty()).then(|| v.trim().to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_version_skips_warnings() {
        let text = "Warning: could not connect to a running Ollama instance\n\
                    Warning: client version is 0.40.15\n";
        assert_eq!(parse_ollama_version(text).as_deref(), Some("0.40.15"));
        assert_eq!(
            parse_ollama_version("ollama version is 0.5.7\n").as_deref(),
            Some("0.5.7")
        );
        assert_eq!(parse_ollama_version("no version here"), None);
    }

    #[test]
    fn ollama_list_takes_first_column() {
        let text = "NAME ID SIZE MODIFIED\nllama3:8b abc 4.7 GB 2 days ago\n\n";
        assert_eq!(parse_ollama_list(text), vec!["llama3:8b".to_string()]);
    }

    #[test]
    fn llama_version_reads_version_line() {
        assert_eq!(
            parse_llama_version("version: 4567 (abc1234)\nbuilt with gcc\n").as_deref(),
            Some("4567 (abc1234)")
        );
    }

    #[test]
    fn os_release_falls_back_to_name_and_version() {
        assert_eq!(
            parse_os_release("NAME=\"Ubuntu\"\nVERSION_ID=\"24.04\"\n").as_deref(),
            Some("Ubuntu 24.04")
        );
    }

    #[test]
    fn effective_width_is_min_of_max_and_current() {
        assert_eq!(effective_width(Some(16), Some(4)), 4);
        assert_eq!(effective_width(Some(8), Some(8)), 8);
        assert_eq!(effective_width(Some(16), Some(0)), 16);
        assert_eq!(effective_width(Some(16), None), 16);
        assert_eq!(effective_width(None, Some(4)), 4);
        assert_eq!(effective_width(None, None), 0);
    }

    #[test]
    fn nvidia_na_fields_become_unknown() {
        let csv =
            "0, NVIDIA Test GPU, 8188, [N/A], 575.64, 4, 8, [N/A], [N/A], [N/A], [N/A], Enabled\n";
        let (gpus, driver) = parse_nvidia_smi(csv);
        assert_eq!(driver.as_deref(), Some("575.64"));
        assert_eq!(gpus[0].vram_used_mb, None);
        assert_eq!(gpus[0].pcie_gen_current, None);
        assert_eq!(gpus[0].power_limit_w, 0);
        assert!(gpus[0].drives_display);
    }
}

/// Sonames listed by `ldconfig -p`, e.g. `libcudart.so.13` from
/// `\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.13`.
/// The header line (`N libs found in cache ...`) has no `lib` prefix and is skipped.
pub fn parse_ldconfig(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| name.starts_with("lib") && name.contains(".so"))
        .map(str::to_string)
        .collect()
}

/// CUDA majors N where `libcudart.so.N`, `libcublas.so.N` and `libcublasLt.so.N` are all in
/// `names`, ascending and without duplicates.
pub fn cuda_majors(names: &[String]) -> Vec<u32> {
    let has = |n: &str| names.iter().any(|x| x == n);
    let mut majors: Vec<u32> = names
        .iter()
        .filter_map(|n| n.strip_prefix("libcudart.so."))
        .filter_map(|v| v.parse::<u32>().ok())
        .filter(|&m| {
            has(&format!("libcublas.so.{m}")) && has(&format!("libcublasLt.so.{m}"))
        })
        .collect();
    majors.sort_unstable();
    majors.dedup();
    majors
}

#[cfg(test)]
mod cuda_tests {
    use super::*;

    /// Lines as `ldconfig -p` prints them, including the header and a lib with no CUDA partner.
    const SAMPLE: &str = "\
1234 libs found in cache `/etc/ld.so.cache'
\tlibvulkan.so.1 (libc6,x86-64) => /lib64/libvulkan.so.1
\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.13
\tlibcublas.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcublas.so.13
\tlibcublasLt.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcublasLt.so.13
\tlibcudart.so.12 (libc6,x86-64) => /opt/cuda12/lib64/libcudart.so.12
\tlibcublas.so.12 (libc6,x86-64) => /opt/cuda12/lib64/libcublas.so.12
\tlibcudnn.so.9 (libc6,x86-64) => /usr/lib64/libcudnn.so.9
";

    #[test]
    fn ldconfig_sonames_skip_the_header() {
        let names = parse_ldconfig(SAMPLE);
        assert_eq!(names.len(), 7);
        assert!(names.contains(&"libvulkan.so.1".to_string()));
        assert!(!names.iter().any(|n| n.starts_with("1234")));
    }

    #[test]
    fn cuda_major_needs_cudart_cublas_and_cublaslt() {
        // 12 lacks libcublasLt.so.12 in the sample, so only 13 counts.
        assert_eq!(cuda_majors(&parse_ldconfig(SAMPLE)), vec![13]);
        assert!(cuda_majors(&[]).is_empty());
    }
}
