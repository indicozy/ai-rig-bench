//! `arb-pipeline site`: a static catalog of GPU and model pages, built from the v1.1 pack and the
//! published rows file. Every page is rendered from the embedded templates; nothing from post
//! text is read or written.

mod bands;
pub mod data;
mod pages;
pub mod render;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail};
use rig_pack::AnyPack;
use rig_types::Tier;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use data::{CatalogGpu, Group, GroupKey};
use render::{place_bars, GpuLink, GpuPage, MeasuredSection, ModelLine, ModelPage};

const STYLE_CSS: &str = include_str!("static/style.css");
const SORT_JS: &str = include_str!("static/sort.js");
const SEARCH_JS: &str = include_str!("static/search.js");
const FONT_WOFF2: &[u8] = include_bytes!("static/fonts/archivo-latin-wdth-wght.woff2");
const FONT_LICENCE: &[u8] = include_bytes!("static/fonts/OFL.txt");
const DISCLAIMER: &str = include_str!("../../../../DISCLAIMER.md");
const PACK_NAME: &str = "pack-v1.1.json";

/// A GPU page is indexable with this many measured rows, or this many tier measured/near entries.
const GPU_INDEX_MEASURED: usize = 1;
const GPU_INDEX_GOOD_LIST: usize = 5;
/// A model page is indexable from this many results.
const MODEL_INDEX_RESULTS: usize = 3;

#[derive(Debug, Clone)]
pub struct Opts {
    pub pack: PathBuf,
    pub rows: PathBuf,
    pub out: PathBuf,
    pub origin: String,
}

/// What a run wrote and counted, for the report.
#[derive(Debug, Default)]
pub struct Report {
    pub gpu_pages: usize,
    pub gpu_indexable: usize,
    pub model_pages: usize,
    pub model_indexable: usize,
    pub catalog_gpus: usize,
    pub files: usize,
    pub bytes: u64,
    pub load: data::LoadStats,
    pub generated_at: String,
}

#[derive(Serialize)]
struct Common<'a> {
    origin: &'a str,
    path: &'a str,
    title: &'a str,
    description: &'a str,
    noindex: bool,
}

#[derive(Serialize)]
struct HomeCtx<'a> {
    #[serde(flatten)]
    common: Common<'a>,
    results: usize,
    generated_at: &'a str,
    gpus: &'a [GpuLink],
    comparison: Option<render::Comparison>,
}

#[derive(Serialize)]
struct GpusCtx<'a> {
    #[serde(flatten)]
    common: Common<'a>,
    gpus: &'a [GpuLink],
    generated_at: &'a str,
}

#[derive(Serialize)]
struct GpuCtx<'a> {
    #[serde(flatten)]
    common: Common<'a>,
    gpu: &'a GpuPage,
    generated_at: &'a str,
}

#[derive(Serialize)]
struct ModelCtx<'a> {
    #[serde(flatten)]
    common: Common<'a>,
    model: &'a ModelPage,
    generated_at: &'a str,
}

#[derive(Serialize)]
struct PageCtx<'a> {
    #[serde(flatten)]
    common: Common<'a>,
    heading: &'a str,
    paragraphs: &'a [String],
    body: &'a str,
    jsonld: Option<String>,
    generated_at: &'a str,
}

/// Measured groups for one GPU and device count, as table sections.
fn sections_for(groups: &BTreeMap<GroupKey, Group>, id: &str) -> Vec<MeasuredSection> {
    let mut single = Vec::new();
    let mut multi = Vec::new();
    for (key, g) in groups.iter().filter(|(k, _)| k.gpu == id) {
        let row = render::measured_row(key, g);
        match key.devices {
            1 => single.push(row),
            _ => multi.push(row),
        }
    }
    let mut out = Vec::new();
    if !single.is_empty() {
        out.push(MeasuredSection {
            title: "Measured, one card".to_string(),
            rows: single,
        });
    }
    if !multi.is_empty() {
        out.push(MeasuredSection {
            title: "Two of this card".to_string(),
            rows: multi,
        });
    }
    // One scale per table, so the bars in a section compare.
    for s in &mut out {
        place_bars(&mut s.rows.iter_mut().map(|r| &mut r.bar).collect::<Vec<_>>());
    }
    out
}

/// The vendor as the site shows it.
pub fn vendor_label(vendor: &str) -> String {
    match vendor.to_lowercase().as_str() {
        "nvidia" => "NVIDIA".to_string(),
        "amd" => "AMD".to_string(),
        "intel" => "Intel".to_string(),
        "apple" => "Apple".to_string(),
        other => {
            let mut c = other.chars();
            c.next()
                .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
        }
    }
}

/// The card's display name: the catalog name, with the vendor in front unless it already has it.
fn gpu_name(g: &CatalogGpu) -> String {
    if g.name.to_lowercase().starts_with(&g.vendor.to_lowercase()) {
        return g.name.clone();
    }
    format!("{} {}", vendor_label(&g.vendor), g.name)
}

/// JSON for an inline `application/ld+json` block: `<`, `>` and `&` escaped so it cannot end the
/// script element.
fn jsonld(value: &Value) -> String {
    value
        .to_string()
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
}

/// Write one page to `out/<rel>/index.html` (or `out/index.html` for the root).
fn write_page(out: &Path, rel: &str, html: &str, report: &mut Report) -> Result<()> {
    let dir = out.join(rel.trim_matches('/'));
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    write_file(&dir.join("index.html"), html.as_bytes(), report)
}

fn write_file(path: &Path, bytes: &[u8], report: &mut Report) -> Result<()> {
    fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    report.files += 1;
    report.bytes += bytes.len() as u64;
    Ok(())
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Paragraphs of a plain-text document: blank-line separated blocks, whitespace collapsed.
fn paragraphs_of(text: &str) -> Vec<String> {
    text.split("\n\n")
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty())
        .collect()
}

fn static_paragraphs(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|s| s.to_string()).collect()
}

pub fn run(opts: &Opts) -> Result<Report> {
    let any =
        AnyPack::load(&opts.pack).with_context(|| format!("loading {}", opts.pack.display()))?;
    let pack = data::v11(&any)?;
    let models: Value = serde_json::from_str(data::MODELS_JSON).context("bundled models.json")?;
    let gpus_json: Value = serde_json::from_str(data::GPUS_JSON).context("bundled gpus.json")?;
    let catalog = data::catalog_gpus(&gpus_json);
    let inverse = data::inverse_model_ids(&models, pack);
    let (rows, load) = data::load_rows(&opts.rows, pack, &inverse)?;
    let groups = data::aggregate(&rows);
    let results = rows.len();
    let bands = bands::Bands::load(&opts.pack)?;
    // MoE models by their short name, as the list rows carry them.
    let moe_labels: BTreeSet<String> = data::moe_ids(&models)
        .iter()
        .map(|id| rig_list::short_name(id).to_string())
        .collect();
    let generated_at = pack.generated_at.clone().unwrap_or_default();
    let names: BTreeMap<String, String> = catalog
        .iter()
        .map(|g| (g.id.clone(), gpu_name(g)))
        .collect();

    let env = render::environment()?;
    let mut report = Report {
        catalog_gpus: catalog.len(),
        load,
        generated_at: generated_at.clone(),
        ..Report::default()
    };

    // GPU pages: every catalog card with a runnable list or a measured result. Thin pages stay
    // generated (they are linked from /gpus/) but are noindex and out of the sitemap.
    let moe_ids = data::moe_ids(&models);
    let mut pages: Vec<(GpuLink, GpuPage)> = Vec::new();
    let mut slugs = BTreeSet::new();
    // Canonical id -> (name, slug) for the home comparison.
    let mut cards: BTreeMap<String, (String, String)> = BTreeMap::new();
    for g in &catalog {
        let entries = data::runnable_list(g, &models, &gpus_json, &any);
        let good = entries
            .iter()
            .filter(|e| matches!(e.speed.prose.tier, Tier::Measured | Tier::Near))
            .count();
        let mut list: Vec<render::ListRow> = entries
            .iter()
            .map(|e| {
                let moe = moe_labels.contains(&e.model);
                // Rough guesses and unknowns are checked against the unseen-card tiers.
                let seen = !matches!(e.speed.prose.tier, Tier::Rough | Tier::Unknown);
                render::list_row(e, bands.band(moe, seen))
            })
            .collect();
        place_bars(&mut list.iter_mut().map(|r| &mut r.bar).collect::<Vec<_>>());
        let two = data::two_card_list(g, &models, &gpus_json, &any);
        let mut engines = render::engine_tables(&[&entries, &two], &moe_ids);
        for t in &mut engines {
            place_bars(&mut t.rows.iter_mut().map(|r| &mut r.bar).collect::<Vec<_>>());
        }
        let sections = sections_for(&groups, &g.id);
        if list.is_empty() && sections.is_empty() {
            continue;
        }
        let slug = data::slugify(&g.id);
        if slug.is_empty() || !slugs.insert(slug.clone()) {
            bail!("GPU slug collision or empty slug for canonical id {}", g.id);
        }
        let measured_rows = groups
            .iter()
            .filter(|(k, v)| k.gpu == g.id && !v.values.is_empty())
            .count();
        let indexable = measured_rows >= GPU_INDEX_MEASURED || good >= GPU_INDEX_GOOD_LIST;
        let name = names[&g.id].clone();
        let vendor_label = vendor_label(&g.vendor);
        let vram_gb = format!("{:.0}", g.vram_gb);
        let result_count: usize = sections
            .iter()
            .flat_map(|s| s.rows.iter())
            .map(|r| r.n)
            .sum();
        let link = GpuLink {
            slug: slug.clone(),
            name: name.clone(),
            vendor: g.vendor.clone(),
            vendor_label: vendor_label.clone(),
            vram_gb: vram_gb.clone(),
            list_count: list.len(),
            result_count,
            indexable,
        };
        let page = GpuPage {
            slug,
            name,
            vendor: g.vendor.clone(),
            vendor_label,
            indexable,
            vram_gb,
            list,
            engines,
            sections,
        };
        cards.insert(g.id.clone(), (link.name.clone(), link.slug.clone()));
        pages.push((link, page));
    }
    pages.sort_by(|a, b| {
        (a.0.vendor.as_str(), a.0.name.as_str()).cmp(&(b.0.vendor.as_str(), b.0.name.as_str()))
    });
    report.gpu_pages = pages.len();
    report.gpu_indexable = pages.iter().filter(|(l, _)| l.indexable).count();

    // Model pages: every model with at least one usable row (outlier-only lines count as usable).
    let mut by_model: BTreeMap<String, Vec<(&GroupKey, &Group)>> = BTreeMap::new();
    for (key, g) in &groups {
        if key.model_slug.is_empty() {
            continue;
        }
        by_model
            .entry(key.model_slug.clone())
            .or_default()
            .push((key, g));
    }
    let mut model_pages: Vec<ModelPage> = Vec::new();
    for (slug, mut items) in by_model {
        items.sort_by(|a, b| {
            (
                &a.0.gpu,
                a.0.devices,
                &a.0.quant,
                &a.0.test_kind,
                a.0.tokens,
                &a.0.api,
            )
                .cmp(&(
                    &b.0.gpu,
                    b.0.devices,
                    &b.0.quant,
                    &b.0.test_kind,
                    b.0.tokens,
                    &b.0.api,
                ))
        });
        let label = items[0].0.model_label.clone();
        let results: usize = items.iter().map(|(_, g)| g.values.len()).sum();
        let mut lines: Vec<ModelLine> = items
            .iter()
            .map(|(key, g)| {
                let row = render::measured_row(key, g);
                ModelLine {
                    gpu_slug: data::slugify(&key.gpu),
                    gpu: names
                        .get(&key.gpu)
                        .cloned()
                        .unwrap_or_else(|| key.gpu.clone()),
                    devices: key.devices,
                    quant: row.quant,
                    test: row.test,
                    tokens: row.tokens,
                    api: row.api,
                    n: row.n,
                    excluded: row.excluded,
                    median: row.median,
                    range: row.range,
                    bar: row.bar,
                }
            })
            .collect();
        place_bars(&mut lines.iter_mut().map(|r| &mut r.bar).collect::<Vec<_>>());
        model_pages.push(ModelPage {
            slug,
            label,
            results,
            indexable: results >= MODEL_INDEX_RESULTS,
            lines,
        });
    }
    report.model_pages = model_pages.len();
    report.model_indexable = model_pages.iter().filter(|m| m.indexable).count();

    let out = &opts.out;
    fs::create_dir_all(out.join("static/fonts"))
        .with_context(|| format!("creating {}", out.display()))?;
    write_file(
        &out.join("static/style.css"),
        STYLE_CSS.as_bytes(),
        &mut report,
    )?;
    write_file(&out.join("static/sort.js"), SORT_JS.as_bytes(), &mut report)?;
    write_file(&out.join("static/search.js"), SEARCH_JS.as_bytes(), &mut report)?;
    write_file(
        &out.join("static/fonts/archivo-latin-wdth-wght.woff2"),
        FONT_WOFF2,
        &mut report,
    )?;
    write_file(&out.join("static/fonts/OFL.txt"), FONT_LICENCE, &mut report)?;

    let origin = opts.origin.trim_end_matches('/');
    let mut sitemap: Vec<String> = Vec::new();
    let add_page = |rel: &str, indexable: bool, sitemap: &mut Vec<String>| {
        if indexable {
            sitemap.push(format!("{origin}{rel}"));
        }
    };

    let mut home_gpus: Vec<GpuLink> = pages
        .iter()
        .map(|(l, _)| l.clone())
        .filter(|l| l.indexable)
        .collect();
    home_gpus.sort_by(|a, b| {
        b.result_count
            .cmp(&a.result_count)
            .then(a.name.cmp(&b.name))
    });
    let comparison = render::comparison(&groups, &cards);
    let home = HomeCtx {
        common: Common {
            origin,
            path: "/",
            title: "ai-rig-bench",
            description: "Which AI models run on your GPU, and how fast.",
            noindex: false,
        },
        results,
        generated_at: &generated_at,
        gpus: &home_gpus,
        comparison,
    };
    write_page(
        out,
        "",
        &render::render(&env, "home.html", &home)?,
        &mut report,
    )?;
    add_page("/", true, &mut sitemap);

    let links: Vec<GpuLink> = pages.iter().map(|(l, _)| l.clone()).collect();
    let gpus = GpusCtx {
        common: Common {
            origin,
            path: "/gpus/",
            title: "Pick your GPU · ai-rig-bench",
            description: "Every GPU we have a runnable list or a measured result for.",
            noindex: false,
        },
        gpus: &links,
        generated_at: &generated_at,
    };
    write_page(
        out,
        "gpus",
        &render::render(&env, "gpus.html", &gpus)?,
        &mut report,
    )?;
    add_page("/gpus/", true, &mut sitemap);

    for (_, page) in &pages {
        let path = format!("/gpu/{}/", page.slug);
        let title = format!("{} · ai-rig-bench", page.name);
        let ctx = GpuCtx {
            common: Common {
                origin,
                path: &path,
                title: &title,
                description: "Runnable list and measured results for one GPU.",
                noindex: !page.indexable,
            },
            gpu: page,
            generated_at: &generated_at,
        };
        let html = render::render(&env, "gpu.html", &ctx)?;
        write_page(out, &format!("gpu/{}", page.slug), &html, &mut report)?;
        add_page(&path, page.indexable, &mut sitemap);
    }

    for model in &model_pages {
        let path = format!("/model/{}/", model.slug);
        let title = format!("{} · ai-rig-bench", model.label);
        let ctx = ModelCtx {
            common: Common {
                origin,
                path: &path,
                title: &title,
                description: "Which GPUs run this model, and how fast, from measured results.",
                noindex: !model.indexable,
            },
            model,
            generated_at: &generated_at,
        };
        let html = render::render(&env, "model.html", &ctx)?;
        write_page(out, &format!("model/{}", model.slug), &html, &mut report)?;
        add_page(&path, model.indexable, &mut sitemap);
    }

    // Static pages.
    let methodology_body = pages::methodology(&bands, results);
    let methodology: Vec<String> = Vec::new();
    let terms_body = paragraphs_of(DISCLAIMER);
    let get_body = pages::get();
    let get: Vec<String> = Vec::new();
    let data_text = static_paragraphs(&[
        "The data pack is one JSON file: the fit used for the runnable lists, the measured cells, the GPU and model tables, and the aliases used to read GPU names. It is versioned; this build reads v1.1.",
        "The rows behind the measured results come from the llama.cpp GitHub discussions. Outliers are flagged, not removed from the file.",
    ]);
    let data_ld = jsonld(&serde_json::json!({
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "ai-rig-bench data pack",
        "description": "Fit tables and measured llama.cpp results for the ai-rig-bench runnable lists.",
        "url": format!("{origin}/data/"),
        "dateModified": generated_at,
        "distribution": [{
            "@type": "DataDownload",
            "encodingFormat": "application/json",
            "contentUrl": format!("{origin}/data/{PACK_NAME}")
        }]
    }));
    type StaticPage<'a> = (
        &'a str,
        &'a str,
        &'a str,
        &'a str,
        &'a [String],
        Option<String>,
        bool,
    );
    let static_pages: [StaticPage; 4] = [
        (
            "/methodology/",
            "Methodology · ai-rig-bench",
            "How the runnable list, the tiers and the measured results work.",
            "Methodology",
            &methodology,
            None,
            false,
        ),
        (
            "/terms/",
            "Terms · ai-rig-bench",
            "Terms and disclaimer for ai-rig-bench.",
            "Terms",
            &terms_body,
            None,
            false,
        ),
        (
            "/get/",
            "Get the app · ai-rig-bench",
            "Download the airig app for Linux, and see what it shows.",
            "Get the app",
            &get,
            None,
            false,
        ),
        (
            "/data/",
            "Data · ai-rig-bench",
            "The ai-rig-bench data pack: what it holds and how to get it.",
            "Data",
            &data_text,
            Some(data_ld),
            false,
        ),
    ];
    for (path, title, description, heading, paragraphs, ld, noindex) in static_pages {
        let body = match path {
            "/methodology/" => methodology_body.as_str(),
            "/get/" => get_body.as_str(),
            _ => "",
        };
        let ctx = PageCtx {
            common: Common {
                origin,
                path,
                title,
                description,
                noindex,
            },
            heading,
            paragraphs,
            body,
            jsonld: ld,
            generated_at: &generated_at,
        };
        let html = render::render(&env, "page.html", &ctx)?;
        write_page(out, path.trim_matches('/'), &html, &mut report)?;
        add_page(path, true, &mut sitemap);
    }
    let data_dir = out.join("data");
    fs::create_dir_all(&data_dir).with_context(|| format!("creating {}", data_dir.display()))?;
    let pack_bytes =
        fs::read(&opts.pack).with_context(|| format!("reading {}", opts.pack.display()))?;
    write_file(&data_dir.join(PACK_NAME), &pack_bytes, &mut report)?;

    let not_found = PageCtx {
        common: Common {
            origin,
            path: "/404.html",
            title: "Page not found · ai-rig-bench",
            description: "This page does not exist.",
            noindex: true,
        },
        heading: "Page not found",
        paragraphs: &static_paragraphs(&["The page you asked for is not here. Try the GPU list."]),
        body: "",
        jsonld: None,
        generated_at: &generated_at,
    };
    write_file(
        &out.join("404.html"),
        render::render(&env, "page.html", &not_found)?.as_bytes(),
        &mut report,
    )?;

    let robots = format!("User-agent: *\nAllow: /\n\nSitemap: {origin}/sitemap.xml\n");
    write_file(&out.join("robots.txt"), robots.as_bytes(), &mut report)?;

    let lastmod = generated_at.get(..10).unwrap_or("").to_string();
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n",
    );
    sitemap.sort();
    for url in &sitemap {
        xml.push_str("  <url><loc>");
        xml.push_str(&xml_escape(url));
        xml.push_str("</loc>");
        if !lastmod.is_empty() {
            xml.push_str("<lastmod>");
            xml.push_str(&lastmod);
            xml.push_str("</lastmod>");
        }
        xml.push_str("</url>\n");
    }
    xml.push_str("</urlset>\n");
    write_file(&out.join("sitemap.xml"), xml.as_bytes(), &mut report)?;

    Ok(report)
}
