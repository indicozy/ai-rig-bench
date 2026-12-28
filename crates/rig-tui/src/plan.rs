//! The install plan for one entry (tech-design 5.2-5.4): typed steps, the engine state, the disk
//! check and the uninstall note. One builder feeds the Install plan screen and the Agent prompt,
//! so the two cannot drift. Pure data: nothing here touches the disk or the network.

use std::collections::HashSet;

use rig_types::{Gpu, ListDocument, ListEntry, Mode};
use serde_json::{Value, json};

/// Schema tag of the plan JSON: the `plan_install` result and the block in the Agent prompt.
pub const PLAN_SCHEMA: &str = "airig-plan/1";

/// Where the user systemd units are written (no root needed).
///
/// The systemd unit is the only write the plan makes outside the install root and `CONFIG_DIR`.
/// Its target is exactly `~/.config/systemd/user/airig-<id>.service`; the executor enforces that
/// exact pattern and refuses any other path.
pub const UNIT_DIR: &str = "~/.config/systemd/user";
/// Where the Ollama Modelfiles are written.
pub const CONFIG_DIR: &str = "~/.local/share/airig";
/// Port llama-server listens on, from the design's health check.
pub const LLAMA_PORT: u16 = 8080;
/// The pinned llama.cpp release table. Read at build time.
const ENGINES_JSON: &str = include_str!("../../../catalog/engines.json");
/// Port Ollama listens on by default.
pub const OLLAMA_PORT: u16 = 11434;

/// One typed step of a plan. The variants are the step kinds of tech-design 5.2.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Fetch one pinned GGUF file (one step per shard) from an allow-listed host at a pinned
    /// revision; the hash is checked before use.
    Download {
        url: String,
        dest: String,
        /// Exact size in bytes; the executor checks it before it hashes the file.
        bytes: u64,
        /// The same size in GB, for the screen.
        size_gb: f32,
        /// Lowercase hex SHA-256, or [`NOT_PINNED`] when the catalog has none.
        sha256: String,
    },
    /// Unpack a `.tar.gz` or `.zip` that an earlier `Download` of this plan fetched, into a
    /// directory under the install root. The executor checks every entry.
    Extract {
        /// The `dest` of the earlier download.
        src: String,
        /// The directory to unpack into, under the install root.
        dest: String,
    },
    /// Write a file that the plan owns (a systemd unit, a Modelfile).
    WriteFile {
        path: String,
        content: Vec<String>,
        /// The one line worth showing on the screen, e.g. the ExecStart line.
        key_line: String,
    },
    /// Run a program with an argument array, never a shell string.
    Run { argv: Vec<String> },
    /// `ollama pull` by tag.
    EnginePull { tag: String },
    /// Check that a local endpoint answers.
    Health { url: String },
}

impl Step {
    /// Short name of the step kind, as shown in the plan.
    pub fn kind(&self) -> &'static str {
        match self {
            Step::Download { .. } => "download",
            Step::Extract { .. } => "extract",
            Step::WriteFile { .. } => "write_file",
            Step::Run { .. } => "run",
            Step::EnginePull { .. } => "engine_pull",
            Step::Health { .. } => "check",
        }
    }

    /// One line: what the step does.
    pub fn title(&self) -> String {
        match self {
            Step::Download { url, dest, .. } => {
                let file = dest.rsplit('/').next().unwrap_or(dest);
                let host = url.split("//").nth(1).unwrap_or(url);
                let host = host.split('/').next().unwrap_or(host);
                if host == "github.com" {
                    // The engine archive: name the release tag and, when the file has one, the CUDA version.
                    let tag = url.split('/').skip_while(|s| *s != "download").nth(1).unwrap_or(file);
                    let cuda = file.split_once("cuda-").map(|(_, rest)| {
                        rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect::<String>()
                    });
                    match cuda.filter(|v| !v.is_empty()) {
                        Some(v) => format!("llama.cpp {tag} (cuda {v}) from {host}"),
                        None => format!("llama.cpp {tag} from {host}"),
                    }
                } else {
                    format!("model {file} from {host}")
                }
            }
            Step::Extract { src, dest } => format!("extract {src} into {dest}"),
            Step::WriteFile { path, .. } => format!("write {path}"),
            Step::Run { argv } => argv.join(" "),
            Step::EnginePull { tag } => format!("ollama pull {tag}"),
            Step::Health { url } => format!("GET {url}"),
        }
    }
}

/// Shown in place of a SHA-256 the catalog has not pinned yet. The download is not verified.
pub const NOT_PINNED: &str = "not pinned yet";

/// Whether the engine the entry needs is already on the machine.
#[derive(Debug, Clone, PartialEq)]
pub enum EngineState {
    Installed { version: Option<String> },
    Missing,
}

/// Everything the screens and the agent prompt show about installing one entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub model: String,
    pub quant: String,
    pub engine: String,
    pub engine_state: EngineState,
    pub mode: Mode,
    pub context: u32,
    /// Short name used for file and service names, e.g. `qwen3-30b-a3b-q4-k-m`.
    pub slug: String,
    pub steps: Vec<Step>,
    pub disk_needed_gb: f32,
    pub disk_free_gb: Option<f32>,
    /// What `airig uninstall` removes, one item per line.
    pub uninstall: Vec<String>,
    /// Root-relative path of the llama-server binary this plan installs. When it already exists,
    /// the engine steps can be skipped. None for Ollama plans. rig-install does not act on this
    /// yet (a follow-up).
    pub engine_check: Option<String>,
    /// argv that starts the service once the plan has run. Kept out of `steps`. rig-install does
    /// not act on this yet (a follow-up).
    pub optional_start: Option<Vec<String>>,
    /// Why this llama.cpp backend was chosen, e.g. `cuda 13.5: system has CUDA 13 runtime`.
    /// Empty for Ollama plans.
    pub backend_note: String,
}

/// Builds the plan for `e` on the rig in `doc`. Fails when the catalog has no pinned artifact
/// for the entry, because then there is nothing safe to download.
pub fn build(doc: &ListDocument, e: &ListEntry) -> Result<Plan, String> {
    let artifact = e.artifact.as_ref().ok_or_else(|| {
        format!(
            "{} {} has no pinned artifact in the catalog, so there is no plan",
            e.model, e.quant
        )
    })?;
    let slug = id_of(doc, e);
    let engine_state = match doc
        .rig
        .installed_engines
        .iter()
        .find(|x| x.name.eq_ignore_ascii_case(&e.engine))
    {
        Some(x) => EngineState::Installed {
            version: x.version.clone(),
        },
        None => EngineState::Missing,
    };
    let disk_free_gb = doc.rig.disk_free_gb;

    if e.engine.eq_ignore_ascii_case("ollama") {
        let tag = artifact
            .ollama_tag
            .clone()
            .ok_or_else(|| format!("{} has no Ollama tag in the catalog", e.model))?;
        let modelfile = format!("{CONFIG_DIR}/Modelfile-{slug}");
        let num_ctx = format!("PARAMETER num_ctx {}", e.context.recommended);
        let steps = vec![
            Step::EnginePull { tag: tag.clone() },
            Step::WriteFile {
                path: modelfile.clone(),
                content: vec![format!("FROM {tag}"), num_ctx.clone()],
                key_line: num_ctx,
            },
            Step::Run {
                argv: vec![
                    "ollama".into(),
                    "create".into(),
                    format!("airig-{slug}"),
                    "-f".into(),
                    modelfile.clone(),
                ],
            },
            Step::Health {
                url: format!("http://localhost:{OLLAMA_PORT}/api/version"),
            },
        ];
        return Ok(Plan {
            model: e.model.clone(),
            quant: e.quant.clone(),
            engine: e.engine.clone(),
            engine_state,
            backend_note: String::new(),
            mode: e.mode,
            context: e.context.recommended,
            slug: slug.clone(),
            steps,
            disk_needed_gb: e.file_size_gb,
            disk_free_gb,
            uninstall: vec![
                format!("the Ollama model airig-{slug} (ollama rm)"),
                format!("the Modelfile {modelfile}"),
                "Ollama itself stays installed".into(),
            ],
            engine_check: None,
            optional_start: None,
        });
    }

    let Some(repo) = artifact.repo.as_ref() else {
        return Err(format!(
            "{} {} has no GGUF file in the catalog",
            e.model, e.quant
        ));
    };
    if artifact.files.is_empty() {
        return Err(format!(
            "{} {} has no pinned files in the catalog",
            e.model, e.quant
        ));
    }
    // A pinned commit when the catalog has one; `main` only as the fallback.
    let revision = artifact.revision.as_deref().unwrap_or("main");
    // The root is resolved now so the unit can hold absolute paths (see `install_root`).
    let root = install_root()?;
    let dests: Vec<String> = artifact
        .files
        .iter()
        .map(|f| format!("{root}/models/{}", f.file))
        .collect();
    // llama-server takes the first shard; it loads the rest by name.
    let dest = dests[0].clone();
    let unit = format!("{UNIT_DIR}/airig-{slug}.service");
    let service = format!("airig-{slug}.service");
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let choice = llama_backend(
        os,
        &doc.rig.gpus,
        &doc.rig.cuda_runtimes,
        doc.rig.vulkan_loader,
        &catalog_cuda_versions(os, arch)?,
    );
    // AMD cards are only served by the Vulkan build, so a CPU plan would not run them.
    let amd = all_amd(&doc.rig.gpus);
    if amd && choice.backend == "cpu" {
        return Err("libvulkan.so.1 not found: an AMD card needs the Vulkan loader and the Mesa Vulkan driver (packages vulkan-loader and mesa-vulkan-drivers, or libvulkan1 and mesa-vulkan-drivers)".into());
    }
    let mut backend_note = choice.note.clone();
    if amd && choice.backend == "vulkan" {
        backend_note = "vulkan: AMD card, libvulkan.so.1 found".into();
    }
    let engine = llama_release(os, arch, choice.backend, choice.cuda_version.as_deref())?;
    // The engine folder names the backend too, so a different build never reuses a stale engine.
    let backend_tag = match choice.cuda_version.as_deref() {
        Some(v) if choice.backend == "cuda" => format!("cuda{v}"),
        _ => choice.backend.to_string(),
    };
    let engine_rel = format!("engines/llama.cpp-{}-{backend_tag}", engine.tag);
    let engine_dir = format!("{root}/{engine_rel}");
    // llama-server's path inside the extract dir comes from the catalog (`server_path`).
    let server_rel = engine.server_path.clone();
    let engine_bin = format!("{engine_dir}/{server_rel}");
    let archive = format!("{root}/downloads/{}", engine.name);
    let ngl = if e.mode == Mode::Cpu { "0" } else { "99" };
    let one_gpu = e.mode == Mode::OneGpu;
    let mut args: Vec<String> = vec![
        engine_bin.clone(),
        "-m".into(),
        dest,
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        LLAMA_PORT.to_string(),
        "-ngl".into(),
        ngl.into(),
    ];
    // one_gpu: the unit sees one card only. The device env lines are below in `env_lines`.
    let mut env_lines: Vec<String> = Vec::new();
    if one_gpu {
        let n = one_gpu_index(&doc.rig.gpus).to_string();
        match choice.backend {
            "cuda" => env_lines.extend([
                "Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID".to_string(),
                format!("Environment=CUDA_VISIBLE_DEVICES={n}"),
            ]),
            // AMD cards: no device variable. The Vulkan order is not checked here.
            "vulkan" if !amd => env_lines.push(format!("Environment=GGML_VK_VISIBLE_DEVICES={n}")),
            _ => {}
        }
        // Index 0 is the only visible card; no split across cards.
        args.extend(["--split-mode".into(), "none".into(), "--main-gpu".into(), "0".into()]);
        // Two different AMD cards: the Vulkan order of the one-card install is unknown.
        if amd && doc.rig.gpus.windows(2).any(|w| w[0].name != w[1].name || w[0].vram_mb != w[1].vram_mb) {
            backend_note.push_str("\nwarning: two different AMD cards: a one-card install may start on either; check with `llama-server --list-devices`");
        }
    }
    if e.mode == Mode::LayerSplit {
        args.extend(["--split-mode".into(), "layer".into()]);
        // Cards of different sizes: no ratio, so llama.cpp splits by free memory, as the fit does. An even split
        // would overfill the smaller card.
        if doc.rig.gpus.windows(2).all(|w| w[0].vram_mb == w[1].vram_mb) {
            let split = vec!["1"; doc.rig.gpus.len().max(1)].join(",");
            args.extend(["--tensor-split".into(), split]);
        }
    }
    args.extend([
        "-c".into(),
        e.context.recommended.to_string(),
        "-fa".into(),
        "on".into(),
    ]);
    let exec = format!("ExecStart={}", args.join(" "));
    let mut content = vec![
        "[Unit]".to_string(),
        format!("Description=airig: {} {} (llama-server)", e.model, e.quant),
        "[Service]".to_string(),
    ];
    content.extend(env_lines.iter().cloned());
    content.extend([
        exec.clone(),
        "Restart=on-failure".to_string(),
        "[Install]".to_string(),
        "WantedBy=default.target".to_string(),
    ]);
    let mut steps: Vec<Step> = vec![
        Step::Download {
            url: engine.url,
            dest: archive.clone(),
            bytes: engine.bytes,
            size_gb: engine.bytes as f32 / 1e9,
            sha256: if engine.sha256.is_empty() {
                NOT_PINNED.to_string()
            } else {
                engine.sha256
            },
        },
        Step::Extract {
            src: archive,
            dest: engine_dir.clone(),
        },
    ];
    steps.extend(
        artifact
            .files
            .iter()
            .zip(&dests)
            .map(|(f, d)| Step::Download {
                url: format!("https://huggingface.co/{repo}/resolve/{revision}/{}", f.file),
                dest: d.clone(),
                bytes: f.bytes,
                size_gb: f.bytes as f32 / 1e9,
                sha256: if f.sha256.is_empty() {
                    NOT_PINNED.to_string()
                } else {
                    f.sha256.clone()
                },
            }),
    );
    // No Health step and no `enable --now`: the start is `optional_start`, shown after the plan.
    steps.extend([
        Step::WriteFile {
            path: unit.clone(),
            content,
            key_line: exec,
        },
        Step::Run {
            argv: vec!["systemctl".into(), "--user".into(), "daemon-reload".into()],
        },
    ]);
    Ok(Plan {
        model: e.model.clone(),
        quant: e.quant.clone(),
        engine: e.engine.clone(),
        engine_state,
        mode: e.mode,
        context: e.context.recommended,
        slug: slug.clone(),
        steps,
        disk_needed_gb: e.file_size_gb + engine.bytes as f32 / 1e9,
        disk_free_gb,
        uninstall: dests
            .iter()
            .map(|d| format!("the model file {d}"))
            .chain([
                format!("the llama.cpp folder {engine_dir}"),
                format!("the unit file {unit}"),
                format!("the user service {service} (stopped and disabled)"),
            ])
            .collect(),
        engine_check: Some(format!("{engine_rel}/{server_rel}")),
        backend_note,
        optional_start: Some(vec![
            "systemctl".into(),
            "--user".into(),
            "start".into(),
            service,
        ]),
    })
}

/// The install root the plan writes into: `$XDG_DATA_HOME/airig` when set to an absolute path,
/// else `~/.local/share/airig`. Same rule as `rig_install::Config::from_env`.
pub fn install_root() -> Result<String, String> {
    if let Some(d) = std::env::var_os("XDG_DATA_HOME")
        .filter(|d| std::path::Path::new(d).is_absolute())
    {
        return Ok(format!("{}/airig", std::path::Path::new(&d).display()));
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .ok_or("HOME is not set")?;
    Ok(format!(
        "{}/.local/share/airig",
        std::path::Path::new(&home).display()
    ))
}

/// The GPU a one_gpu unit runs on, as an index into `gpus` (the Rig's order). An entry carries no
/// predicted GPU index, so this is the card with the most free VRAM (total minus used, unknown
/// used counts as 0). Ties go to the lowest index. 0 when the Rig lists no GPU.
pub fn one_gpu_index(gpus: &[rig_types::Gpu]) -> usize {
    let mut best = (0usize, i64::MIN);
    for (i, g) in gpus.iter().enumerate() {
        let free = i64::from(g.vram_mb) - i64::from(g.vram_used_mb.unwrap_or(0));
        if free > best.1 {
            best = (i, free);
        }
    }
    best.0
}

/// The llama.cpp backend for this rig and why. macOS gets Metal. On Linux a CUDA build needs
/// an NVIDIA GPU and the CUDA runtime libraries (`cudart`, `cublas`, `cublasLt`) of the same
/// major on the system: the release CUDA assets do not bundle them. Otherwise any GPU with
/// libvulkan.so.1 gets Vulkan, and everything else gets CPU.
/// `catalog_cuda` lists the `cuda_version` strings of the catalog's CUDA assets, e.g. `13.5`.
/// TODO: Windows CUDA assets ship with separate cudart packs; the detector does not probe them.
pub fn llama_backend(
    os: &str,
    gpus: &[Gpu],
    cuda_runtimes: &[u32],
    vulkan_loader: bool,
    catalog_cuda: &[String],
) -> LlamaChoice {
    let choice = |backend: &'static str, cuda_version: Option<String>, note: String| LlamaChoice {
        backend,
        cuda_version,
        note,
    };
    if os == "macos" {
        return choice("metal", None, "metal: macOS".into());
    }
    let names: Vec<String> = gpus.iter().map(|g| g.name.to_ascii_lowercase()).collect();
    let nvidia = names.iter().any(|n| n.starts_with("nvidia"));
    let mut majors: Vec<u32> = catalog_cuda.iter().filter_map(|v| cuda_major(v)).collect();
    majors.sort_unstable();
    majors.dedup();
    if nvidia {
        let best = catalog_cuda
            .iter()
            .filter_map(|v| cuda_major(v).map(|m| (m, v)))
            .filter(|(m, _)| cuda_runtimes.contains(m))
            .max_by_key(|(m, _)| *m);
        if let Some((major, version)) = best {
            return choice(
                "cuda",
                Some(version.clone()),
                format!("cuda {version}: system has CUDA {major} runtime"),
            );
        }
    }
    let list = majors.iter().map(u32::to_string).collect::<Vec<_>>().join("/");
    if !gpus.is_empty() && vulkan_loader {
        let note = if nvidia {
            format!("vulkan: no CUDA {list} runtime libraries found (install the CUDA toolkit for faster speeds)")
        } else {
            "vulkan: GPU has no CUDA build here, libvulkan.so.1 found".into()
        };
        return choice("vulkan", None, note);
    }
    let note = if gpus.is_empty() {
        "cpu: no GPU found".to_string()
    } else {
        "cpu: no CUDA runtime libraries and no libvulkan.so.1 found".to_string()
    };
    choice("cpu", None, note)
}

/// True when every card was read from sysfs as AMD (`vendor` is `amd`). False for no card.
fn all_amd(gpus: &[Gpu]) -> bool {
    !gpus.is_empty() && gpus.iter().all(|g| g.vendor.as_deref() == Some("amd"))
}

/// The backend picked by [`llama_backend`]: the catalog backend name, the CUDA build version
/// when it is a CUDA build, and the reason for the plan.
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaChoice {
    pub backend: &'static str,
    pub cuda_version: Option<String>,
    pub note: String,
}

/// The major of a CUDA version string: `13.5` -> `13`.
fn cuda_major(version: &str) -> Option<u32> {
    version.split('.').next()?.parse().ok()
}

/// The `cuda_version` strings of the catalog's CUDA llama.cpp assets for `os` and `arch`.
fn catalog_cuda_versions(os: &str, arch: &str) -> Result<Vec<String>, String> {
    let arch = catalog_arch(arch);
    let cat: Value = serde_json::from_str(ENGINES_JSON)
        .map_err(|e| format!("catalog/engines.json: {e}"))?;
    let assets: &[Value] = cat["llama_cpp"]["assets"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    Ok(assets
        .iter()
        .filter(|a| a["os"] == os && a["arch"] == arch && a["backend"] == "cuda")
        .filter_map(|a| a["cuda_version"].as_str().map(str::to_owned))
        .collect())
}

/// `std::env::consts::ARCH` names the machines the catalog calls `x64` and `arm64`.
fn catalog_arch(arch: &str) -> &str {
    match arch {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        other => other,
    }
}

/// One pinned llama.cpp release asset, read from `catalog/engines.json`.
struct LlamaAsset {
    tag: String,
    name: String,
    url: String,
    bytes: u64,
    sha256: String,
    /// llama-server relative to the extract dir, e.g. `llama-b12887/llama-server`.
    server_path: String,
}

/// The catalog's llama.cpp asset for `os`, `arch` and `backend`, falling back to CPU. A CUDA
/// build is the one with `cuda_version`.
fn llama_release(
    os: &str,
    arch: &str,
    backend: &str,
    cuda_version: Option<&str>,
) -> Result<LlamaAsset, String> {
    let arch = catalog_arch(arch);
    let cat: Value = serde_json::from_str(ENGINES_JSON)
        .map_err(|e| format!("catalog/engines.json: {e}"))?;
    let rel = &cat["llama_cpp"];
    let tag = rel["tag"]
        .as_str()
        .ok_or("catalog/engines.json has no llama_cpp tag")?;
    let assets: &[Value] = rel["assets"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let pick = |backend: &str| {
        assets
            .iter()
            .filter(|a| a["os"] == os && a["arch"] == arch && a["backend"] == backend)
            .filter(|a| cuda_version.is_none_or(|v| a["cuda_version"] == v))
            .min_by_key(|a| cuda_rank(a))
    };
    let asset = pick(backend)
        .or_else(|| pick("cpu"))
        .ok_or_else(|| format!("no llama.cpp build for {os} {arch}"))?;
    let text = |k: &str| {
        asset[k]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| format!("engines.json asset has no {k}"))
    };
    Ok(LlamaAsset {
        tag: tag.to_owned(),
        name: text("name")?,
        url: text("browser_download_url")?,
        bytes: asset["size"]
            .as_u64()
            .ok_or("engines.json asset has no size")?,
        sha256: text("sha256")?,
        server_path: text("server_path")?,
    })
}

/// Sort key for CUDA builds: `12.8` -> `(12, 8)`. Other builds sort as `(0, 0)`.
fn cuda_rank(a: &Value) -> (u32, u32) {
    let v = a["cuda_version"].as_str().unwrap_or("0.0");
    let mut parts = v.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
}

/// Lowercase letters, digits and dashes: `Qwen3 30B-A3B` + `Q4_K_M` -> `qwen3-30b-a3b-q4-k-m`.
fn slugify(raw: &str) -> String {
    let mut out = String::new();
    for c in raw.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// The base slug of one entry: `Qwen3 30B-A3B` + `Q4_K_M` -> `qwen3-30b-a3b-q4-k-m`.
pub fn slug_of(e: &ListEntry) -> String {
    slugify(&format!("{} {}", e.model, e.quant))
}

/// The id of every entry in `doc`, in list order. It is the slug, and the mode is appended only
/// where two entries share a slug (`qwen3-8b-q6-k-one-gpu`). A repeat that still clashes gets `-2`, `-3`.
pub fn entry_ids(doc: &ListDocument) -> Vec<String> {
    let base: Vec<String> = doc.entries.iter().map(slug_of).collect();
    let mut ids = base.clone();
    for (i, e) in doc.entries.iter().enumerate() {
        if base.iter().filter(|s| **s == base[i]).count() > 1 {
            ids[i] = slugify(&format!("{} {} {}", e.model, e.quant, e.mode.label()));
        }
    }
    let mut taken = HashSet::new();
    ids.into_iter()
        .map(|id| {
            let mut cand = id.clone();
            let mut k = 2;
            while taken.contains(&cand) {
                cand = format!("{id}-{k}");
                k += 1;
            }
            taken.insert(cand.clone());
            cand
        })
        .collect()
}

/// The id of `e` in `doc` (see `entry_ids`). An entry that is not in `doc` gets its base slug.
pub fn id_of(doc: &ListDocument, e: &ListEntry) -> String {
    match doc.entries.iter().position(|x| std::ptr::eq(x, e)) {
        Some(i) => entry_ids(doc).swap_remove(i),
        None => slug_of(e),
    }
}

/// The plan as `airig-plan/1` JSON, for `plan_install` and the Agent prompt. `id` is the entry id
/// from `entry_ids`. Plan only: nothing is run.
pub fn plan_json(p: &Plan, id: &str) -> Value {
    let steps: Vec<Value> = p
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| step_json(i + 1, s))
        .collect();
    let (installed, version) = match &p.engine_state {
        EngineState::Installed { version } => (true, version.clone()),
        EngineState::Missing => (false, None),
    };
    json!({
        "schema": PLAN_SCHEMA,
        "id": id,
        "executes": false,
        "note": "Plan only. airig mcp runs nothing. Check every sha256 before use.",
        "model": p.model,
        "quant": p.quant,
        "engine": p.engine,
        "engine_installed": installed,
        "engine_version": version,
        "mode": p.mode.label(),
        "context": p.context,
        "slug": p.slug,
        "disk": { "needed_gb": p.disk_needed_gb, "free_gb": p.disk_free_gb },
        "steps": steps,
        "uninstall": p.uninstall,
    })
}

fn step_json(n: usize, s: &Step) -> Value {
    let body = match s {
        Step::Download {
            url,
            dest,
            bytes,
            size_gb,
            sha256,
        } => {
            json!({ "url": url, "dest": dest, "bytes": bytes, "size_gb": size_gb, "sha256": sha256 })
        }
        Step::WriteFile {
            path,
            content,
            key_line,
        } => {
            json!({ "path": path, "content": content, "key_line": key_line })
        }
        Step::Run { argv } => json!({ "argv": argv, "command": argv.join(" ") }),
        Step::EnginePull { tag } => {
            json!({ "tag": tag, "command": format!("ollama pull {tag}") })
        }
        Step::Health { url } => json!({ "url": url }),
        Step::Extract { src, dest } => json!({ "src": src, "dest": dest }),
    };
    let mut out = json!({ "n": n, "kind": s.kind(), "title": s.title() });
    if let (Value::Object(o), Value::Object(b)) = (&mut out, body) {
        o.extend(b);
    }
    out
}

/// A hash shortened for the screen: first 12 hex digits and an ellipsis.
pub fn short_hash(sha256: &str) -> String {
    if sha256 == NOT_PINNED {
        return sha256.to_string();
    }
    format!("{}…", sha256.chars().take(12).collect::<String>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_entry_ids_are_unique() {
        let doc = crate::demo_document();
        let ids = entry_ids(&doc);
        assert_eq!(ids.len(), doc.entries.len());
        let unique: HashSet<&String> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len(), "ids clash: {ids:?}");
    }

    /// The demo entry 3 with its artifact replaced by `artifact`.
    fn entry_with_artifact(artifact: rig_types::Artifact) -> (ListDocument, ListEntry) {
        let mut doc = crate::demo_document();
        let mut e = doc.entries[2].clone();
        e.artifact = Some(artifact);
        doc.entries[2] = e.clone();
        (doc, e)
    }

    #[test]
    fn sharded_quant_plans_one_pinned_download_per_shard() {
        let shard = |file: &str, bytes: u64, sha: &str| rig_types::ArtifactFile {
            file: file.into(),
            bytes,
            sha256: sha.into(),
        };
        let (doc, e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Llama-3.3-70B-Instruct-GGUF".into()),
            file: Some("Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00001-of-00002.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("8f14c5c5d06fca109ff16f94496147a8479711de".into()),
            files: vec![
                shard(
                    "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00001-of-00002.gguf",
                    29_933_778_496,
                    "77ebb031649ac7a16b89b4078feb197d56a61941b703a980233069a2670c811b",
                ),
                shard(
                    "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00002-of-00002.gguf",
                    27_954_369_376,
                    "f50428a8c9912e949f5273174e66c9febdc7cd21617595de2dc0e5c9df536434",
                ),
            ],
        });
        let plan = build(&doc, &e).unwrap();
        let downloads: Vec<&Step> = plan.steps.iter().filter(|s| matches!(s, Step::Download { .. })).collect();
        // The engine archive, then the two shards.
        assert_eq!(downloads.len(), 3);
        assert_eq!(plan.steps.len(), 2 + 2 + 2, "engine download and extract, two shards, write, run");
        match downloads[2] {
            Step::Download { url, dest, bytes, sha256, .. } => {
                assert_eq!(
                    url,
                    "https://huggingface.co/unsloth/Llama-3.3-70B-Instruct-GGUF/resolve/8f14c5c5d06fca109ff16f94496147a8479711de/Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00002-of-00002.gguf"
                );
                assert!(dest.ends_with("00002-of-00002.gguf"), "{dest}");
                assert_eq!(*bytes, 27_954_369_376);
                assert_eq!(sha256, "f50428a8c9912e949f5273174e66c9febdc7cd21617595de2dc0e5c9df536434");
            }
            _ => unreachable!(),
        }
        assert!(plan.steps.iter().all(|s| !s.title().contains("/main/")));
        assert_eq!(plan.uninstall.iter().filter(|u| u.starts_with("the model file")).count(), 2);
    }

    #[test]
    fn unsharded_qwen3_8b_q6_k_plan_uses_revision_and_pinned_sha() {
        let (doc, e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Qwen3-8B-GGUF".into()),
            file: Some("Qwen3-8B-Q6_K.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
            files: vec![rig_types::ArtifactFile {
                file: "Qwen3-8B-Q6_K.gguf".into(),
                bytes: 6_725_900_096,
                sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
            }],
        });
        let plan = build(&doc, &e).unwrap();
        assert_eq!(plan.steps.len(), 5);
        match &plan.steps[2] {
            Step::Download { url, bytes, sha256, .. } => {
                assert_eq!(
                    url,
                    "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/a6adef130ffb23ddaf1a62fec9dced968c9bc482/Qwen3-8B-Q6_K.gguf"
                );
                assert_eq!(*bytes, 6_725_900_096);
                assert_eq!(sha256, "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827");
            }
            other => panic!("first step is not a download: {other:?}"),
        }
        let json = plan_json(&plan, "x");
        assert_eq!(json["steps"][2]["sha256"], "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827");
        assert_eq!(json["steps"][2]["bytes"], 6_725_900_096_u64);
    }

    #[test]
    fn shared_slug_gets_the_mode_appended() {
        let mut doc = crate::demo_document();
        let mut twin = doc.entries[0].clone();
        twin.mode = if twin.mode == Mode::Cpu { Mode::OneGpu } else { Mode::Cpu };
        doc.entries.push(twin);
        let ids = entry_ids(&doc);
        let last = ids.last().unwrap();
        assert!(last.ends_with(&slugify(doc.entries.last().unwrap().mode.label())), "{last}");
        let first = &doc.entries[0];
        assert_eq!(ids[0], slugify(&format!("{} {} {}", first.model, first.quant, first.mode.label())));
        let unique: HashSet<&String> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn shared_slug_plans_get_different_units() {
        let mut doc = crate::demo_document();
        let mut twin = doc.entries[0].clone();
        twin.mode = if twin.mode == Mode::Cpu { Mode::OneGpu } else { Mode::Cpu };
        doc.entries.push(twin);
        let last = doc.entries.len() - 1;
        let a = build(&doc, &doc.entries[0]).expect("first plan");
        let b = build(&doc, &doc.entries[last]).expect("twin plan");
        let ids = entry_ids(&doc);
        assert_eq!(a.slug, ids[0]);
        assert_eq!(b.slug, ids[last]);
        assert_ne!(a.slug, b.slug);
        let unit = |p: &Plan| {
            p.steps
                .iter()
                .find_map(|s| match s {
                    Step::WriteFile { path, .. } if path.ends_with(".service") => Some(path.clone()),
                    _ => None,
                })
                .expect("a unit file step")
        };
        assert_ne!(unit(&a), unit(&b));
        assert!(unit(&b).contains(&b.slug), "{}", unit(&b));
    }

    fn gpus_named(names: &[&str]) -> Vec<rig_types::Gpu> {
        let doc = crate::demo_document();
        names
            .iter()
            .map(|n| rig_types::Gpu {
                name: (*n).into(),
                ..doc.rig.gpus[0].clone()
            })
            .collect()
    }

    /// The catalog's CUDA versions, as the real `catalog/engines.json` lists them.
    fn catalog_cuda() -> Vec<String> {
        vec!["12.8".into(), "13.5".into()]
    }

    fn backend(gpus: &[Gpu], runtimes: &[u32], vulkan: bool) -> LlamaChoice {
        llama_backend("linux", gpus, runtimes, vulkan, &catalog_cuda())
    }

    #[test]
    fn nvidia_with_cuda13_runtime_takes_the_13_5_asset() {
        let nv = gpus_named(&["NVIDIA GeForce RTX 5060 Ti", "NVIDIA GeForce RTX 5060 Ti"]);
        let c = backend(&nv, &[13], true);
        assert_eq!(c.backend, "cuda");
        assert_eq!(c.cuda_version.as_deref(), Some("13.5"));
        assert_eq!(c.note, "cuda 13.5: system has CUDA 13 runtime");
        let a = llama_release("linux", "x64", "cuda", c.cuda_version.as_deref()).unwrap();
        assert!(a.name.contains("cuda-13.5"), "{}", a.name);
    }

    #[test]
    fn nvidia_with_cuda12_runtime_takes_the_12_8_asset() {
        let nv = gpus_named(&["NVIDIA GeForce RTX 5060 Ti"]);
        let c = backend(&nv, &[12], false);
        assert_eq!(c.cuda_version.as_deref(), Some("12.8"));
        let a = llama_release("linux", "x64", "cuda", c.cuda_version.as_deref()).unwrap();
        assert!(a.name.contains("cuda-12.8"), "{}", a.name);
    }

    #[test]
    fn nvidia_without_cuda_runtime_falls_back_to_vulkan() {
        let nv = gpus_named(&["NVIDIA GeForce RTX 5060 Ti"]);
        let c = backend(&nv, &[], true);
        assert_eq!(c.backend, "vulkan");
        assert_eq!(c.cuda_version, None);
        assert_eq!(
            c.note,
            "vulkan: no CUDA 12/13 runtime libraries found (install the CUDA toolkit for faster speeds)"
        );
        let a = llama_release("linux", "x64", "vulkan", None).unwrap();
        assert!(a.name.contains("vulkan"), "{}", a.name);
    }

    #[test]
    fn nvidia_without_cuda_or_vulkan_is_cpu() {
        let nv = gpus_named(&["NVIDIA GeForce RTX 5060 Ti"]);
        assert_eq!(backend(&nv, &[], false).backend, "cpu");
    }

    #[test]
    fn non_nvidia_gpus_take_vulkan_only_with_the_loader() {
        let amd = gpus_named(&["AMD Radeon RX 7900 XTX"]);
        assert_eq!(backend(&amd, &[], true).backend, "vulkan");
        assert_eq!(backend(&amd, &[], false).backend, "cpu");
        assert_eq!(backend(&gpus_named(&["Intel Arc A770"]), &[], true).backend, "vulkan");
        assert_eq!(backend(&[], &[13], true).backend, "cpu");
    }

    fn amd_gpus(names: &[&str]) -> Vec<rig_types::Gpu> {
        let mut gpus = gpus_named(names);
        for g in &mut gpus {
            g.vendor = Some("amd".into());
        }
        gpus
    }

    fn unit_build(mode: rig_types::Mode, gpus: Vec<rig_types::Gpu>, vulkan: bool) -> Result<Plan, String> {
        let (mut doc, mut e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Qwen3-8B-GGUF".into()),
            file: Some("Qwen3-8B-Q6_K.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
            files: vec![rig_types::ArtifactFile {
                file: "Qwen3-8B-Q6_K.gguf".into(),
                bytes: 6_725_900_096,
                sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
            }],
        });
        doc.rig.gpus = gpus;
        doc.rig.vulkan_loader = vulkan;
        e.mode = mode;
        build(&doc, &e)
    }

    #[test]
    fn one_amd_card_with_the_loader_unit_is_vulkan_without_device_variable() {
        let plan = unit_for(rig_types::Mode::OneGpu, amd_gpus(&["AMD Radeon RX 7900 XTX"]), vec![], true);
        let lines = unit_lines(&plan);
        assert!(!lines.iter().any(|l| l.contains("GGML_VK_VISIBLE_DEVICES") || l.contains("CUDA_")), "{lines:?}");
        let exec = exec_of(&lines);
        assert!(exec.contains(" --split-mode none --main-gpu 0"), "{exec}");
        assert!(exec.contains(" -ngl 99"), "{exec}");
        assert!(plan.engine_check.as_deref().unwrap().starts_with("engines/llama.cpp-b12887-vulkan/"));
        assert_eq!(plan.backend_note, "vulkan: AMD card, libvulkan.so.1 found");
    }

    #[test]
    fn one_amd_card_without_the_loader_is_an_error() {
        let err = unit_build(rig_types::Mode::OneGpu, amd_gpus(&["AMD Radeon RX 7900 XTX"]), false).unwrap_err();
        assert!(err.contains("libvulkan.so.1"), "{err}");
    }

    #[test]
    fn two_identical_amd_cards_split_by_layer_without_warning() {
        let plan = unit_for(rig_types::Mode::LayerSplit, amd_gpus(&["AMD Radeon RX 7900 XTX", "AMD Radeon RX 7900 XTX"]), vec![], true);
        let lines = unit_lines(&plan);
        let exec = exec_of(&lines);
        assert!(exec.contains(" --split-mode layer --tensor-split 1,1"), "{exec}");
        assert!(!lines.iter().any(|l| l.contains("GGML_VK_VISIBLE_DEVICES")), "{lines:?}");
        assert!(!plan.backend_note.contains("warning"), "{}", plan.backend_note);
    }

    #[test]
    fn two_different_amd_cards_one_gpu_warn() {
        let plan = unit_for(rig_types::Mode::OneGpu, amd_gpus(&["AMD Radeon RX 7900 XTX", "AMD Radeon RX 7800 XT"]), vec![], true);
        let lines = unit_lines(&plan);
        assert!(!lines.iter().any(|l| l.contains("GGML_VK_VISIBLE_DEVICES")), "{lines:?}");
        assert!(plan.backend_note.contains("warning: two different AMD cards"), "{}", plan.backend_note);
    }

    #[test]
    fn all_amd_needs_cards_and_the_vendor_tag() {
        assert!(!all_amd(&[]));
        assert!(!all_amd(&gpus_named(&["AMD Radeon RX 7900 XTX"])));
        assert!(all_amd(&amd_gpus(&["AMD Radeon RX 7900 XTX", "AMD Radeon RX 7800 XT"])));
    }

    #[test]
    fn macos_is_metal_whatever_the_gpu() {
        let nv = gpus_named(&["NVIDIA GeForce RTX 5060 Ti"]);
        assert_eq!(llama_backend("macos", &nv, &[], false, &catalog_cuda()).backend, "metal");
    }

    #[test]
    fn llama_release_picks_the_cpu_build() {
        let a = llama_release("linux", "x64", "cuda", Some("12.8")).unwrap();
        assert!(!a.sha256.is_empty());
        let cpu = llama_release("linux", "x64", "cpu", None).unwrap();
        assert!(cpu.name.ends_with("ubuntu-x64.tar.gz"), "{}", cpu.name);
    }

    #[test]
    fn llama_server_path_comes_from_the_catalog() {
        let cuda = llama_release("linux", "x64", "cuda", Some("13.5")).unwrap();
        assert_eq!(cuda.server_path, "llama-b12887/llama-server");
        let win = llama_release("windows", "x64", "cpu", None).unwrap();
        assert_eq!(win.server_path, "llama-server.exe");
        // The b12887 cuda-12.8 layout was checked on a real install; the flag lives in the catalog.
        let cat: Value = serde_json::from_str(ENGINES_JSON).unwrap();
        let verified = cat["llama_cpp"]["assets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["name"].as_str().is_some_and(|n| n.contains("ubuntu-cuda-12.8")))
            .map(|a| a["server_path_verified"] == true);
        assert_eq!(verified, Some(true));
    }

    #[test]
    fn exec_start_of_the_5060_ti_fixture_runs_the_binary_in_the_release_folder() {
        let plan = qwen_q6_plan();
        let exec = match &plan.steps[3] {
            Step::WriteFile { key_line, .. } => key_line.clone(),
            other => panic!("fourth step is not a unit: {other:?}"),
        };
        let argv0 = exec
            .strip_prefix("ExecStart=")
            .and_then(|rest| rest.split(' ').next())
            .expect("ExecStart line");
        assert!(
            argv0.ends_with("engines/llama.cpp-b12887-cuda13.5/llama-b12887/llama-server"),
            "{argv0}"
        );
    }

    /// The qwen3-8b-q6-k plan on a rig with these GPUs and runtimes, in the given mode.
    fn unit_for(mode: rig_types::Mode, gpus: Vec<rig_types::Gpu>, cuda_runtimes: Vec<u32>, vulkan: bool) -> Plan {
        let (mut doc, mut e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Qwen3-8B-GGUF".into()),
            file: Some("Qwen3-8B-Q6_K.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
            files: vec![rig_types::ArtifactFile {
                file: "Qwen3-8B-Q6_K.gguf".into(),
                bytes: 6_725_900_096,
                sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
            }],
        });
        doc.rig.gpus = gpus;
        doc.rig.cuda_runtimes = cuda_runtimes;
        doc.rig.vulkan_loader = vulkan;
        e.mode = mode;
        build(&doc, &e).unwrap()
    }

    /// The unit file lines of a plan (its fourth step).
    fn unit_lines(plan: &Plan) -> Vec<String> {
        match &plan.steps[3] {
            Step::WriteFile { content, .. } => content.clone(),
            other => panic!("fourth step is not a unit: {other:?}"),
        }
    }

    fn exec_of(lines: &[String]) -> String {
        lines.iter().find(|l| l.starts_with("ExecStart=")).expect("ExecStart").clone()
    }

    /// Two 5060 Ti cards; card 0 has 9000 MB in use, card 1 has 100 MB, so card 1 has more free.
    fn two_cards_card1_freer() -> Vec<rig_types::Gpu> {
        let mut gpus = gpus_named(&["NVIDIA GeForce RTX 5060 Ti", "NVIDIA GeForce RTX 5060 Ti"]);
        gpus[0].vram_used_mb = Some(9000);
        gpus[1].vram_used_mb = Some(100);
        gpus
    }

    #[test]
    fn one_gpu_cuda_unit_sees_one_card_and_does_not_split() {
        let plan = unit_for(rig_types::Mode::OneGpu, two_cards_card1_freer(), vec![13], false);
        let lines = unit_lines(&plan);
        assert!(lines.contains(&"Environment=CUDA_DEVICE_ORDER=PCI_BUS_ID".to_string()), "{lines:?}");
        assert!(lines.contains(&"Environment=CUDA_VISIBLE_DEVICES=1".to_string()), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("GGML_VK")), "{lines:?}");
        let exec = exec_of(&lines);
        assert!(exec.contains(" --split-mode none --main-gpu 0"), "{exec}");
        assert!(!exec.contains("tensor-split") && !exec.contains("layer"), "{exec}");
        // Env lines come after [Service] and before ExecStart.
        let svc = lines.iter().position(|l| l == "[Service]").expect("[Service]");
        let ex = lines.iter().position(|l| l.starts_with("ExecStart=")).expect("ExecStart");
        assert!(svc < ex && lines[svc + 1].starts_with("Environment="), "{lines:?}");
        assert!(plan.engine_check.as_deref().unwrap().starts_with("engines/llama.cpp-b12887-cuda13.5/"));
    }

    #[test]
    fn one_gpu_vulkan_unit_uses_the_vulkan_device_variable() {
        let plan = unit_for(rig_types::Mode::OneGpu, two_cards_card1_freer(), vec![], true);
        let lines = unit_lines(&plan);
        assert!(lines.contains(&"Environment=GGML_VK_VISIBLE_DEVICES=1".to_string()), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("CUDA_")), "{lines:?}");
        assert!(exec_of(&lines).contains(" --split-mode none --main-gpu 0"));
        assert!(plan.engine_check.as_deref().unwrap().starts_with("engines/llama.cpp-b12887-vulkan/"));
    }

    #[test]
    fn layer_split_unit_keeps_all_cards_visible() {
        let plan = unit_for(rig_types::Mode::LayerSplit, two_cards_card1_freer(), vec![13], false);
        let lines = unit_lines(&plan);
        assert!(!lines.iter().any(|l| l.starts_with("Environment=")), "{lines:?}");
        let exec = exec_of(&lines);
        assert!(exec.contains("--split-mode layer --tensor-split 1,1"), "{exec}");
        assert!(!exec.contains("--main-gpu"), "{exec}");
    }

    #[test]
    fn one_gpu_index_is_the_card_with_most_free_vram_and_ties_go_low() {
        assert_eq!(one_gpu_index(&two_cards_card1_freer()), 1);
        let mut gpus = two_cards_card1_freer();
        gpus[0].vram_used_mb = None;
        gpus[1].vram_used_mb = None;
        assert_eq!(one_gpu_index(&gpus), 0, "tie goes to the lowest index");
        assert_eq!(one_gpu_index(&[]), 0);
    }

    fn qwen_q6_plan() -> Plan {
        let (doc, e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Qwen3-8B-GGUF".into()),
            file: Some("Qwen3-8B-Q6_K.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
            files: vec![rig_types::ArtifactFile {
                file: "Qwen3-8B-Q6_K.gguf".into(),
                bytes: 6_725_900_096,
                sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
            }],
        });
        build(&doc, &e).unwrap()
    }

    #[test]
    fn llama_plan_installs_the_engine_then_the_unit_without_health_or_enable() {
        let plan = qwen_q6_plan();
        let kinds: Vec<&str> = plan.steps.iter().map(Step::kind).collect();
        assert_eq!(kinds, ["download", "extract", "download", "write_file", "run"]);
        match &plan.steps[1] {
            Step::Extract { src, dest } => {
                assert_eq!(src, match &plan.steps[0] {
                    Step::Download { dest, .. } => dest,
                    other => panic!("engine download missing: {other:?}"),
                });
                assert!(dest.ends_with("/engines/llama.cpp-b12887-cuda13.5"), "{dest}");
            }
            other => panic!("second step is not an extract: {other:?}"),
        }
        match &plan.steps[3] {
            Step::WriteFile { key_line, .. } => {
                assert!(
                    key_line.contains("/engines/llama.cpp-b12887-cuda13.5/llama-b12887/llama-server -m /"),
                    "{key_line}"
                );
                assert!(!key_line.contains("%h"), "{key_line}");
            }
            other => panic!("fourth step is not a unit: {other:?}"),
        }
        assert_eq!(
            plan.engine_check.as_deref(),
            Some("engines/llama.cpp-b12887-cuda13.5/llama-b12887/llama-server")
        );
        let start = plan.optional_start.expect("llama plan has a start");
        assert_eq!(&start[..3], ["systemctl", "--user", "start"]);
        assert!(start[3].starts_with("airig-") && start[3].ends_with(".service"));
    }

    fn qwen_8b_q6_with_mode(mode: Mode) -> Plan {
        let (doc, mut e) = entry_with_artifact(rig_types::Artifact {
            repo: Some("unsloth/Qwen3-8B-GGUF".into()),
            file: Some("Qwen3-8B-Q6_K.gguf".into()),
            sha256: None,
            ollama_tag: None,
            revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
            files: vec![rig_types::ArtifactFile {
                file: "Qwen3-8B-Q6_K.gguf".into(),
                bytes: 6_725_900_096,
                sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
            }],
        });
        e.mode = mode;
        build(&doc, &e).unwrap()
    }

    /// The ExecStart line of the unit, which carries the mode's flags.
    fn exec_start(plan: &Plan) -> &str {
        plan.steps
            .iter()
            .find_map(|s| match s {
                Step::WriteFile { key_line, .. } => Some(key_line.as_str()),
                _ => None,
            })
            .expect("unit step")
    }

    #[test]
    fn one_gpu_unit_has_no_layer_split_flags() {
        let plan = qwen_8b_q6_with_mode(Mode::OneGpu);
        assert_eq!(plan.mode, Mode::OneGpu);
        let line = exec_start(&plan);
        assert!(line.contains(" -ngl 99 "), "{line}");
        assert!(line.contains(" --split-mode none --main-gpu 0 "), "{line}");
        assert!(!line.contains("--split-mode layer"), "{line}");
        assert!(!line.contains("--tensor-split"), "{line}");
    }

    #[test]
    fn layer_split_unit_has_the_split_flags() {
        let plan = qwen_8b_q6_with_mode(Mode::LayerSplit);
        let line = exec_start(&plan);
        assert!(line.contains("--split-mode layer --tensor-split"), "{line}");
    }
}

#[cfg(test)]
mod title_tests {
    use super::*;

    #[test]
    fn download_titles_name_the_engine_and_the_model() {
        let engine = Step::Download {
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12887/llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz".into(),
            dest: "engine/llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz".into(),
            bytes: 1,
            size_gb: 0.0,
            sha256: NOT_PINNED.into(),
        };
        assert_eq!(engine.title(), "llama.cpp b12887 (cuda 12.8) from github.com");
        let cpu = Step::Download {
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b12887/llama-b12887-bin-ubuntu-x64.tar.gz".into(),
            dest: "engine/llama-b12887-bin-ubuntu-x64.tar.gz".into(),
            bytes: 1,
            size_gb: 0.0,
            sha256: NOT_PINNED.into(),
        };
        assert_eq!(cpu.title(), "llama.cpp b12887 from github.com");
        let model = Step::Download {
            url: "https://huggingface.co/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/Qwen3-8B-Q6_K.gguf".into(),
            dest: "models/Qwen3-8B-Q6_K.gguf".into(),
            bytes: 1,
            size_gb: 0.0,
            sha256: NOT_PINNED.into(),
        };
        assert_eq!(model.title(), "model Qwen3-8B-Q6_K.gguf from huggingface.co");
    }
}
