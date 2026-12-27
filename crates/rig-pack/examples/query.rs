//! Usage: `cargo run -p rig-pack --example query -- <pack.json>`
//! Queries RTX 5060 Ti / CUDA / llama 7B Q4_0 tg128 at depth 0 with flash attention on.

use rig_pack::{Gate, Pack, Query};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: query <pack.json>");
        std::process::exit(2);
    });
    let pack = match Pack::load(&path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let query = Query {
        gpu: "NVIDIA GeForce RTX 5060 Ti".to_string(),
        backend: "CUDA".to_string(),
        model_family: "llama".to_string(),
        params_b: 6.74,
        model_bytes: (3.56 * 1024f64 * 1024.0 * 1024.0) as u64,
        quant: "Q4_0".to_string(),
        test_kind: "tg".to_string(),
        depth: Some(0),
        fa: Some(true),
        tokens: None,
    };
    match pack.query(&query, &Gate::default()) {
        Some(e) => {
            println!("tps    {:.4}", e.tps);
            println!("low    {:.4}", e.low);
            println!("high   {:.4}", e.high);
            println!("tier   {:?}", e.tier);
            println!("n      {}", e.n);
            println!("newest {}", e.newest.as_deref().unwrap_or("-"));
            println!("note   {}", e.note.as_deref().unwrap_or("-"));
        }
        None => println!("no estimate (null)"),
    }
}
