//! Unit tests for the site data helpers. Golden and fixture-based render tests are still to do.

use super::data::{self, Group, GroupKey, Row};
use super::render;

fn row(outlier: bool, tps: f64) -> Row {
    Row {
        gpu: "nvidia-rtx-3090-24gb".to_string(),
        devices: 1,
        model_label: "Llama 2 7B (llama-bench reference)".to_string(),
        model_slug: "llama-2-7b".to_string(),
        quant: "Q4_0".to_string(),
        test_kind: "pp".to_string(),
        tokens: 512,
        api: "CUDA".to_string(),
        tps,
        outlier,
    }
}

#[test]
fn slugify_keeps_words() {
    assert_eq!(
        data::slugify("NVIDIA RTX 3090 (24GB)"),
        "nvidia-rtx-3090-24gb"
    );
    assert_eq!(data::slugify("  --a//b--  "), "a-b");
}

#[test]
fn outliers_are_excluded_from_median_and_range() {
    let rows = [
        row(false, 5000.0),
        row(false, 5200.0),
        row(false, 5100.0),
        row(true, 9000.0),
    ];
    let groups = data::aggregate(&rows);
    assert_eq!(groups.len(), 1);
    let g: &Group = groups.values().next().expect("one group");
    assert_eq!(g.excluded, 1);
    assert_eq!(g.median(), Some(5100.0));
    assert_eq!(g.range(), Some((5000.0, 5200.0)));
}

#[test]
fn single_and_two_card_rows_never_share_a_group() {
    let mut two = row(false, 9000.0);
    two.devices = 2;
    let groups = data::aggregate(&[row(false, 5000.0), two]);
    assert_eq!(groups.len(), 2);
    let keys: Vec<&GroupKey> = groups.keys().collect();
    assert_ne!(keys[0].devices, keys[1].devices);
}

#[test]
fn llama_7b_reference_label_and_slug() {
    let inverse = std::collections::BTreeMap::new();
    let (label, slug) = data::model_identity("llama-7b", &inverse);
    assert_eq!(label, data::LLAMA_REFERENCE_LABEL);
    assert_eq!(slug, data::LLAMA_REFERENCE_SLUG);
}

#[test]
fn median_of_even_count_is_mean_of_middle_pair() {
    let g = Group {
        values: vec![4.0, 1.0, 3.0, 2.0],
        excluded: 0,
    };
    assert_eq!(g.median(), Some(2.5));
    assert_eq!(Group::default().median(), None);
}

// Fixture tests: a synthetic pack and rows file under tests/fixtures, rendered in full.

use super::{Opts, run};
use std::fs;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Render the fixture into a fresh directory under the system temp dir; removed by the caller.
fn render_fixture(tag: &str) -> PathBuf {
    let out = std::env::temp_dir().join(format!("arb-site-test-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let f = fixtures();
    run(&Opts {
        pack: f.join("pack-tiny.json"),
        rows: f.join("rows-tiny.csv"),
        out: out.clone(),
        origin: "https://example.test".to_string(),
    })
    .expect("site run on the fixture");
    out
}

/// Every file under `dir`, with its text.
fn all_files(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d).expect("read dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(text) = fs::read_to_string(&p) {
                out.push((p, text));
            }
        }
    }
    out
}

fn golden(name: &str, actual: &str) {
    let path = fixtures().join("golden").join(name);
    if std::env::var("UPDATE").is_ok() {
        fs::create_dir_all(path.parent().expect("parent")).expect("golden dir");
        fs::write(&path, actual).expect("write golden");
        return;
    }
    let expected = fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing golden {}; run with UPDATE=1", path.display()));
    assert_eq!(
        actual, expected,
        "golden {name} differs; run with UPDATE=1 if intended"
    );
}

#[test]
fn golden_gpu_and_model_pages() {
    let out = render_fixture("golden");
    let gpu = fs::read_to_string(out.join("gpu/nvidia-m40-24gb/index.html")).expect("gpu page");
    let model = fs::read_to_string(out.join("model/qwen-qwen2-5-14b-instruct/index.html"))
        .expect("model page");
    golden("gpu-nvidia-m40-24gb.html", &gpu);
    golden("model-qwen-qwen2-5-14b-instruct.html", &model);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn model_raw_script_never_reaches_output() {
    let out = render_fixture("script");
    for (p, text) in all_files(&out) {
        assert!(
            !text.contains("alert(1)"),
            "model_raw leaked into {}",
            p.display()
        );
        assert!(
            !text.contains("<script>alert"),
            "raw script in {}",
            p.display()
        );
    }
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn origin_override_leaves_no_default_host() {
    let out = render_fixture("origin");
    for (p, text) in all_files(&out) {
        assert!(
            !text.contains("indicozy.dev"),
            "default host in {}",
            p.display()
        );
    }
    let _ = fs::remove_dir_all(&out);
}

/// The `href` values of one page that start with a single slash.
fn internal_hrefs(text: &str) -> Vec<String> {
    text.split("href=\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next())
        .filter(|h| h.starts_with('/') && !h.starts_with("//"))
        .map(|h| h.split(['#', '?']).next().unwrap_or("").to_string())
        .collect()
}

#[test]
fn every_internal_href_resolves_to_a_generated_file() {
    let out = render_fixture("links");
    let mut checked = 0;
    for (p, text) in all_files(&out) {
        if p.extension().and_then(|e| e.to_str()) != Some("html") {
            continue;
        }
        for href in internal_hrefs(&text) {
            let rel = href.trim_start_matches('/');
            let target = if rel.is_empty() || rel.ends_with('/') {
                out.join(rel).join("index.html")
            } else {
                out.join(rel)
            };
            assert!(
                target.is_file(),
                "{} links to {href}, which is not generated",
                p.display()
            );
            checked += 1;
        }
    }
    assert!(checked > 20, "the link check saw only {checked} links");
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn index_rule_keeps_thin_pages_out_of_sitemap() {
    let out = render_fixture("index");
    let sitemap = fs::read_to_string(out.join("sitemap.xml")).expect("sitemap");
    // The M40 has measured rows: indexable. The llama page has two results: noindex, not listed.
    assert!(sitemap.contains("/gpu/nvidia-m40-24gb/"));
    assert!(sitemap.contains("/model/qwen-qwen2-5-14b-instruct/"));
    assert!(!sitemap.contains("/model/llama-2-7b/"));
    let llama = fs::read_to_string(out.join("model/llama-2-7b/index.html")).expect("model page");
    assert!(llama.contains("<meta name=\"robots\" content=\"noindex\">"));
    let m40 = fs::read_to_string(out.join("gpu/nvidia-m40-24gb/index.html")).expect("gpu page");
    assert!(!m40.contains("content=\"noindex\""));
    let robots = fs::read_to_string(out.join("robots.txt")).expect("robots");
    assert!(robots.contains("Sitemap: https://example.test/sitemap.xml"));
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn methodology_and_get_pages_carry_the_fixed_terms() {
    let out = render_fixture("t11");
    let method = fs::read_to_string(out.join("methodology/index.html")).expect("methodology");
    assert!(method.contains("8 of 10"));
    assert!(method.contains("estimated adjustment"));
    // The fixture pack has no intervals block, so every tier row says so.
    assert!(method.contains("no checked range"));
    let get = fs::read_to_string(out.join("get/index.html")).expect("get");
    assert!(!get.to_lowercase().contains("coming soon"));
    assert!(get.contains("releases/download/v0.1.0/airig-v0.1.0-x86_64-linux.tar.gz"));
    assert!(!get.contains("cargo build"));
    assert!(get.contains("<pre><code>"));
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn place_bars_scales_to_the_table_max() {
    use super::render::{place_bars, Bar};
    let mut a = Some(Bar::new(18.0, 36.0, 29.0, false, 0));
    let mut b = Some(Bar::new(45.0, 50.0, 48.0, false, 0));
    place_bars(&mut [&mut a, &mut b]);
    let a = a.unwrap();
    let b = b.unwrap();
    assert_eq!((a.x, a.w), (36.0, 36.0));
    assert_eq!((b.x, b.w), (90.0, 10.0));
    assert_eq!(a.tick, 57.7);
    assert_eq!(b.tick, 95.7);
}

#[test]
fn place_bars_clamps_the_tick_inside_the_box() {
    use super::render::{place_bars, Bar};
    let mut a = Some(Bar::new(0.0, 0.0, 0.0, true, 1));
    let mut b = Some(Bar::new(0.0, 0.0, 100.0, true, 1));
    place_bars(&mut [&mut a, &mut b]);
    assert_eq!(a.unwrap().tick, 0.0);
    assert_eq!(b.unwrap().tick, 99.4);
}

#[test]
fn place_bars_skips_empty_tables() {
    use super::render::{place_bars, Bar};
    let mut none: Option<Bar> = None;
    place_bars(&mut []);
    place_bars(&mut [&mut none]);
    assert!(none.is_none());
    let mut zero = Some(Bar::new(0.0, 0.0, 0.0, true, 1));
    place_bars(&mut [&mut zero]);
    let zero = zero.unwrap();
    assert_eq!((zero.x, zero.w, zero.tick), (0.0, 0.0, 0.0));
}

#[test]
fn bar_labels_match_the_table_figures() {
    use super::render::Bar;
    let measured = Bar::new(18.0, 36.0, 29.0, true, 1);
    assert_eq!(measured.label, "29.0 tokens per second, measured, range 18.0 to 36.0");
    let range = Bar::new(18.0, 36.0, 29.0, false, 0);
    assert_eq!(range.label, "29 tokens per second, estimate, range 18 to 36");
    let point = Bar::new(29.0, 29.0, 29.0, true, 1);
    assert_eq!(point.label, "29.0 tokens per second, measured");
    assert!(!point.has_range);
}

/// Text generation rows for one card, one model, one quant, one token count.
fn tg(gpu: &str, slug: &str, quant: &str, tokens: u32, tps: &[f64]) -> Vec<Row> {
    tps.iter()
        .map(|&t| Row {
            gpu: gpu.to_string(),
            devices: 1,
            model_label: format!("Model {slug}"),
            model_slug: slug.to_string(),
            quant: quant.to_string(),
            test_kind: "tg".to_string(),
            tokens,
            api: "CUDA".to_string(),
            tps: t,
            outlier: false,
        })
        .collect()
}

fn cards(ids: &[&str]) -> std::collections::BTreeMap<String, (String, String)> {
    ids.iter()
        .map(|id| (id.to_string(), (format!("Card {id}"), id.to_string())))
        .collect()
}

#[test]
fn comparison_uses_one_key_for_every_bar() {
    let mut rows = Vec::new();
    for gpu in ["card-a", "card-b", "card-c", "card-d"] {
        rows.extend(tg(gpu, "model-x", "Q4_K_M", 128, &[50.0, 52.0]));
        rows.extend(tg(gpu, "model-x", "Q8_0", 128, &[30.0]));
        rows.extend(tg(gpu, "model-y", "Q4_K_M", 128, &[90.0]));
    }
    rows.extend(tg("card-a", "model-x", "Q4_K_M", 128, &[60.0]));
    let groups = data::aggregate(&rows);
    let cmp = render::comparison(&groups, &cards(&["card-a", "card-b", "card-c", "card-d"]))
        .expect("four cards share a key");
    assert_eq!(cmp.model, "Model model-x");
    assert_eq!(cmp.quant, "Q4_K_M");
    assert_eq!(cmp.rows.len(), 4);
    assert!(cmp.rows.iter().all(|r| r.quant == "Q4_K_M"));
}

#[test]
fn comparison_never_pools_two_groups_on_one_card() {
    // Same card, same model and quant, two token counts: only the bigger group is used.
    let mut rows = tg("card-a", "model-x", "Q4_K_M", 128, &[10.0, 11.0]);
    rows.extend(tg("card-a", "model-x", "Q4_K_M", 512, &[40.0, 41.0, 42.0, 43.0, 44.0]));
    rows.extend(tg("card-b", "model-x", "Q4_K_M", 128, &[20.0, 21.0, 22.0]));
    rows.extend(tg("card-c", "model-x", "Q4_K_M", 128, &[30.0]));
    let groups = data::aggregate(&rows);
    let cmp = render::comparison(&groups, &cards(&["card-a", "card-b", "card-c"])).expect("cmp");
    let a = cmp.rows.iter().find(|r| r.slug == "card-a").expect("card a");
    assert_eq!(a.n, 5);
    assert_eq!(a.median, "42.0");
}

#[test]
fn comparison_keeps_six_cards_with_most_results_fastest_first() {
    let ids = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"];
    let mut rows = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        // More results for later cards; speed falls as the card index rises.
        let values: Vec<f64> = (0..=i).map(|k| 100.0 - i as f64 * 5.0 + k as f64 * 0.1).collect();
        rows.extend(tg(id, "model-x", "Q4_K_M", 128, &values));
    }
    let groups = data::aggregate(&rows);
    let cmp = render::comparison(&groups, &cards(&ids)).expect("cmp");
    assert_eq!(cmp.rows.len(), 6);
    // The six with most results are c3..c8, and the fastest of them is c3.
    assert!(cmp.rows.iter().all(|r| r.slug != "c1" && r.slug != "c2"));
    let medians: Vec<f64> = cmp.rows.iter().map(|r| r.median.parse().expect("num")).collect();
    assert!(medians.windows(2).all(|w| w[0] >= w[1]), "fastest first: {medians:?}");
    assert_eq!(cmp.rows[0].slug, "c3");
}

#[test]
fn comparison_is_none_under_three_cards() {
    let mut rows = tg("card-a", "model-x", "Q4_K_M", 128, &[50.0, 51.0]);
    rows.extend(tg("card-b", "model-x", "Q4_K_M", 128, &[40.0]));
    let groups = data::aggregate(&rows);
    assert!(render::comparison(&groups, &cards(&["card-a", "card-b"])).is_none());
}

/// The search box starts hidden and only `search.js` shows it, so the home page must load the script.
#[test]
fn home_page_loads_the_search_script() {
    let out = render_fixture("home-search");
    let html = std::fs::read_to_string(out.join("index.html")).unwrap();
    assert!(html.contains(r#"id="gpu-search""#));
    assert!(html.contains(r#"<script src="/static/search.js" defer>"#));
    assert!(out.join("static/search.js").is_file());
}
