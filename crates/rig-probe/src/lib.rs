//! System RAM bandwidth probe: a short multi-threaded read and copy test.
//!
//! The whole probe takes about 2 s: two tests (read, copy) with a time budget each, plus
//! the one-time touch of the buffer. Passes are timed with `Instant`; the reported figure
//! is the best pass, with the median alongside. GB means 1e9 bytes.
//!
//! Copy throughput counts the bytes copied once (src read + dst written is not doubled),
//! like a memcpy benchmark. No `unsafe` is used except one FFI call to `setpriority`.

use std::collections::HashSet;
use std::fs;
use std::hint::black_box;
use std::thread;
use std::time::{Duration, Instant};

/// Version of the measurement method; bump when the method changes.
pub const PROBE_VERSION: u32 = 1;

const MIB: u64 = 1 << 20;
const BASE_BUFFER: u64 = 512 * MIB;
const MIN_BUFFER: u64 = MIB;
const MAX_THREADS: usize = 16;
const MIN_TEST_MS: u64 = 10;
const MAX_TEST_MS: u64 = 1000;
const DEFAULT_TEST_MS: u64 = 1000;
const MAX_PASSES: usize = 10_000;
/// Busy when the 1-minute load average is above this share of the logical CPUs.
pub const LOAD_BUSY_SHARE: f64 = 0.5;
/// Busy when any GPU reports more than this utilisation (percent).
pub const GPU_BUSY_PCT: f64 = 20.0;
/// Read passes run when the machine is busy; the best one is kept.
pub const BUSY_READ_RUNS: usize = 3;

/// Knobs for `ram_bandwidth`. Every field is clamped to a safe range before use.
#[derive(Debug, Clone, Default)]
pub struct ProbeOpts {
    /// Buffer size in bytes. None = max(512 MiB, 8 x L3), capped at 1/8 of free RAM.
    pub buffer_bytes: Option<u64>,
    /// Time budget per test (read and copy each), in ms. Clamped to 10..=1000.
    pub test_ms: Option<u64>,
    /// Worker threads. None = physical cores (or available parallelism), capped at 16.
    pub threads: Option<usize>,
}

/// Result of a RAM probe. Bandwidths are in GB/s (1e9 bytes per second).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RamProbe {
    pub probe_version: u32,
    /// Best read pass.
    pub ram_read_gbs: f64,
    pub ram_read_median_gbs: f64,
    /// Best copy pass (bytes copied once per pass).
    pub ram_copy_gbs: f64,
    pub ram_copy_median_gbs: f64,
    pub threads_used: usize,
    pub buffer_mib: u64,
    pub passes_read: usize,
    pub passes_copy: usize,
    /// Wall time of the whole probe, in ms.
    pub probe_ms: u64,
    /// The machine was busy (load or GPU use high) when the probe started.
    #[serde(default)]
    pub busy: bool,
}

impl RamProbe {
    /// The probe as pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("RamProbe always serializes")
    }
}

/// True when the 1-minute load is above `LOAD_BUSY_SHARE` of the logical CPUs, or a GPU is above
/// `GPU_BUSY_PCT` (nvidia-smi, when present). Unknown readings count as not busy.
pub fn machine_busy() -> bool {
    load_busy() || gpu_busy()
}

fn load_busy() -> bool {
    let Some(load1) = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|t| parse_loadavg1(&t))
    else {
        return false;
    };
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
    load1 > LOAD_BUSY_SHARE * cpus
}

fn gpu_busy() -> bool {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
        .output();
    let nvidia = match out {
        Ok(o) if o.status.success() => parse_gpu_util(&String::from_utf8_lossy(&o.stdout))
            .iter()
            .any(|&u| u > GPU_BUSY_PCT),
        _ => false,
    };
    nvidia || amd_busy_percents().iter().any(|&u| u > GPU_BUSY_PCT)
}

/// `gpu_busy_percent` of every AMD card (`device/vendor` 0x1002) under /sys/class/drm.
/// Cards whose file is missing or unreadable are skipped.
fn amd_busy_percents() -> Vec<f64> {
    let Ok(dir) = fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in dir.flatten() {
        let name = entry.file_name();
        if !is_card_dir(&name.to_string_lossy()) {
            continue;
        }
        let device = entry.path().join("device");
        let vendor = fs::read_to_string(device.join("vendor")).unwrap_or_default();
        if vendor.trim() != "0x1002" {
            continue;
        }
        if let Some(v) = fs::read_to_string(device.join("gpu_busy_percent"))
            .ok()
            .and_then(|t| parse_amd_busy(&t))
        {
            out.push(v);
        }
    }
    out
}

/// True for the card entries `card<digits>`; connectors such as `card1-DP-1` are not cards.
pub fn is_card_dir(name: &str) -> bool {
    name.strip_prefix("card")
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// The percentage in a `gpu_busy_percent` file; anything that is not a number is None.
pub fn parse_amd_busy(text: &str) -> Option<f64> {
    text.trim().parse().ok()
}

/// The 1-minute load average: the first field of /proc/loadavg.
pub fn parse_loadavg1(text: &str) -> Option<f64> {
    text.split_whitespace().next()?.parse().ok()
}

/// One utilisation percentage per GPU line; `[N/A]` and other non-numbers are skipped.
pub fn parse_gpu_util(text: &str) -> Vec<f64> {
    text.lines().filter_map(|l| l.trim().parse().ok()).collect()
}

/// GPU memory bandwidth. Not implemented yet; always None.
pub fn gpu_bandwidth() -> Option<f64> {
    None
}

/// Clamp a per-test time budget to 10..=1000 ms.
pub fn clamp_test_ms(ms: u64) -> u64 {
    ms.clamp(MIN_TEST_MS, MAX_TEST_MS)
}

/// Clamp a thread count to 1..=16.
pub fn clamp_threads(n: usize) -> usize {
    n.clamp(1, MAX_THREADS)
}

/// Clamp a buffer size: at most 1/8 of free RAM when that is known, at least 1 MiB.
pub fn clamp_buffer(bytes: u64, free_ram: Option<u64>) -> u64 {
    let capped = match free_ram {
        Some(free) => bytes.min(free / 8),
        None => bytes,
    };
    capped.max(MIN_BUFFER)
}

/// The default buffer rule: max(512 MiB, 8 x L3), before the free-RAM cap.
pub fn default_buffer_bytes(l3_bytes: u64) -> u64 {
    BASE_BUFFER.max(l3_bytes.saturating_mul(8))
}

/// Run the RAM probe. Lowers the process priority (nice 10) first, when the OS allows it.
pub fn ram_bandwidth(opts: &ProbeOpts) -> RamProbe {
    let start = Instant::now();
    lower_priority();

    let budget = Duration::from_millis(clamp_test_ms(opts.test_ms.unwrap_or(DEFAULT_TEST_MS)));
    let requested = opts
        .buffer_bytes
        .unwrap_or_else(|| default_buffer_bytes(l3_bytes()));
    let bytes = clamp_buffer(requested, free_ram_bytes());
    let threads = clamp_threads(opts.threads.unwrap_or_else(default_threads));

    let n = (bytes / 8) as usize;
    // A non-zero fill writes every page, so the pages are resident before timing starts.
    let mut buf = vec![1u64; n];

    let busy = machine_busy();
    let read_runs = if busy { BUSY_READ_RUNS } else { 1 };
    let read_gbs: Vec<f64> = (0..read_runs)
        .flat_map(|_| run_test(n as u64 * 8, budget, || read_pass(&buf, threads)).gbs)
        .collect();
    let copy_bytes = (n / 2) as u64 * 8;
    let copy = run_test(copy_bytes, budget, || copy_pass(&mut buf, threads));
    black_box(&buf);

    RamProbe {
        probe_version: PROBE_VERSION,
        ram_read_gbs: best(&read_gbs),
        ram_read_median_gbs: median(&read_gbs),
        ram_copy_gbs: best(&copy.gbs),
        ram_copy_median_gbs: median(&copy.gbs),
        threads_used: threads,
        buffer_mib: bytes / MIB,
        passes_read: read_gbs.len(),
        passes_copy: copy.gbs.len(),
        probe_ms: start.elapsed().as_millis() as u64,
        busy,
    }
}

struct TestResult {
    gbs: Vec<f64>,
}

/// Run `pass` until `budget` is used up (at least one pass), recording GB/s per pass.
fn run_test(bytes: u64, budget: Duration, mut pass: impl FnMut() -> Duration) -> TestResult {
    let mut gbs = Vec::new();
    let mut total = Duration::ZERO;
    while (total < budget || gbs.is_empty()) && gbs.len() < MAX_PASSES {
        let took = pass();
        total += took;
        let secs = took.as_secs_f64();
        if secs > 0.0 {
            gbs.push(bytes as f64 / 1e9 / secs);
        }
    }
    TestResult { gbs }
}

/// One read pass: every thread sums its slice of the buffer.
fn read_pass(buf: &[u64], threads: usize) -> Duration {
    let chunk = buf.len().div_ceil(threads).max(1);
    let start = Instant::now();
    thread::scope(|s| {
        for part in buf.chunks(chunk) {
            s.spawn(move || {
                black_box(sum_u64(part));
            });
        }
    });
    start.elapsed()
}

/// Sum with four independent accumulators so the loop is limited by memory, not add latency.
fn sum_u64(s: &[u64]) -> u64 {
    let (quads, rest) = s.as_chunks::<4>();
    let mut acc = [0u64; 4];
    for q in quads {
        acc[0] = acc[0].wrapping_add(q[0]);
        acc[1] = acc[1].wrapping_add(q[1]);
        acc[2] = acc[2].wrapping_add(q[2]);
        acc[3] = acc[3].wrapping_add(q[3]);
    }
    let tail = rest.iter().fold(0u64, |a, &v| a.wrapping_add(v));
    acc.iter().fold(tail, |a, &v| a.wrapping_add(v))
}

/// One copy pass: the first half of the buffer is copied into the second half, split across
/// threads. Returns the time taken; the bytes copied are half the buffer.
fn copy_pass(buf: &mut [u64], threads: usize) -> Duration {
    let half = buf.len() / 2;
    let (src, dst) = buf.split_at_mut(half);
    let dst = &mut dst[..half];
    let chunk = half.div_ceil(threads).max(1);
    let start = Instant::now();
    thread::scope(|s| {
        for (d, sp) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            s.spawn(move || {
                d.copy_from_slice(sp);
                black_box(d[0]);
            });
        }
    });
    start.elapsed()
}

fn best(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        (s[m - 1] + s[m]) / 2.0
    }
}

/// Free RAM from MemAvailable in /proc/meminfo, in bytes (None when unreadable).
fn free_ram_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available(&text)
}

fn parse_mem_available(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// L3 cache size of cpu0 in bytes, from sysfs (0 when unknown).
fn l3_bytes() -> u64 {
    let base = "/sys/devices/system/cpu/cpu0/cache";
    for i in 0..16 {
        let dir = format!("{base}/index{i}");
        let level = fs::read_to_string(format!("{dir}/level")).unwrap_or_default();
        if level.trim() != "3" {
            continue;
        }
        let size = fs::read_to_string(format!("{dir}/size")).unwrap_or_default();
        if let Some(bytes) = parse_cache_size(&size) {
            return bytes;
        }
    }
    0
}

/// Parse a sysfs cache size such as "32768K", "24M" or "1G".
fn parse_cache_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (digits, mult) = match s.chars().last()? {
        'K' | 'k' => (&s[..s.len() - 1], 1u64 << 10),
        'M' | 'm' => (&s[..s.len() - 1], 1u64 << 20),
        'G' | 'g' => (&s[..s.len() - 1], 1u64 << 30),
        _ => (s, 1),
    };
    digits.parse::<u64>().ok().map(|n| n * mult)
}

/// Worker count: physical cores when known, never more than the available parallelism.
fn default_threads() -> usize {
    let avail = thread::available_parallelism().map_or(1, |n| n.get());
    let phys = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| parse_cpuinfo_cores(&t));
    phys.map_or(avail, |p| p.min(avail))
}

/// Count distinct (physical id, core id) pairs in a /proc/cpuinfo text.
fn parse_cpuinfo_cores(text: &str) -> Option<usize> {
    let mut cores = HashSet::new();
    let mut package = String::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "physical id" => package = value.trim().to_string(),
            "core id" => {
                cores.insert((package.clone(), value.trim().to_string()));
            }
            _ => {}
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

#[cfg(unix)]
fn lower_priority() {
    // SAFETY: setpriority(2) takes only integers and changes this process's nice value;
    // it reads or writes no memory of ours. Failure (for example, no permission to lower a
    // niceness we do not have) is harmless, so the return value is ignored.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
}

#[cfg(not(unix))]
fn lower_priority() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_busy_file_and_card_names() {
        assert_eq!(parse_amd_busy("37\n"), Some(37.0));
        assert_eq!(parse_amd_busy("0"), Some(0.0));
        assert_eq!(parse_amd_busy(""), None);
        assert_eq!(parse_amd_busy("[N/A]"), None);
        assert!(is_card_dir("card0"));
        assert!(is_card_dir("card12"));
        assert!(!is_card_dir("card1-DP-1"));
        assert!(!is_card_dir("card"));
        assert!(!is_card_dir("renderD128"));
    }

    #[test]
    fn smoke_tiny_buffer_gives_finite_positive_bandwidth() {
        let p = ram_bandwidth(&ProbeOpts {
            buffer_bytes: Some(16 * MIB),
            test_ms: Some(50),
            threads: Some(2),
        });
        for v in [p.ram_read_gbs, p.ram_copy_gbs, p.ram_read_median_gbs, p.ram_copy_median_gbs] {
            assert!(v.is_finite() && v > 0.0, "bad value {v}");
        }
        assert_eq!(p.threads_used, 2);
    }

    #[test]
    #[ignore = "full 2 s probe; run with --ignored"]
    fn full_probe_stays_within_budget() {
        let p = ram_bandwidth(&ProbeOpts::default());
        assert!(p.probe_ms < 2500, "probe took {} ms", p.probe_ms);
        assert!(p.ram_read_gbs > 0.0 && p.ram_copy_gbs > 0.0);
        assert!(p.threads_used >= 1 && p.threads_used <= 16);
    }

    #[test]
    fn test_time_is_clamped() {
        assert_eq!(clamp_test_ms(0), 10);
        assert_eq!(clamp_test_ms(50), 50);
        assert_eq!(clamp_test_ms(5_000), 1000);
    }

    #[test]
    fn threads_are_clamped() {
        assert_eq!(clamp_threads(0), 1);
        assert_eq!(clamp_threads(8), 8);
        assert_eq!(clamp_threads(64), 16);
    }

    #[test]
    fn buffer_is_capped_at_one_eighth_of_free_ram() {
        let free = 4096 * MIB;
        assert_eq!(clamp_buffer(8192 * MIB, Some(free)), free / 8);
        assert_eq!(clamp_buffer(16 * MIB, Some(free)), 16 * MIB);
        assert_eq!(clamp_buffer(0, Some(free)), MIN_BUFFER);
        assert_eq!(clamp_buffer(2048 * MIB, None), 2048 * MIB);
    }

    #[test]
    fn default_buffer_is_at_least_512_mib_or_eight_l3() {
        assert_eq!(default_buffer_bytes(0), 512 * MIB);
        assert_eq!(default_buffer_bytes(25 * MIB), 512 * MIB);
        assert_eq!(default_buffer_bytes(128 * MIB), 1024 * MIB);
    }

    #[test]
    fn parses_sysfs_and_meminfo_and_cpuinfo() {
        assert_eq!(parse_cache_size("25600K"), Some(25600 * 1024));
        assert_eq!(parse_cache_size("24M\n"), Some(24 * MIB));
        assert_eq!(parse_cache_size(""), None);
        assert_eq!(
            parse_mem_available("MemTotal: 1 kB\nMemAvailable:   2048 kB\n"),
            Some(2048 * 1024)
        );
        let cpuinfo = "physical id : 0\ncore id : 0\n\nphysical id : 0\ncore id : 0\n\nphysical id : 0\ncore id : 1\n";
        assert_eq!(parse_cpuinfo_cores(cpuinfo), Some(2));
        assert_eq!(parse_cpuinfo_cores("model name : arm\n"), None);
    }

    #[test]
    fn median_handles_odd_and_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
    }

    #[test]
    fn sum_matches_naive() {
        let v: Vec<u64> = (1..=1003).collect();
        assert_eq!(sum_u64(&v), v.iter().sum::<u64>());
    }
}
