//! Parity with the Python reference: every case in `tests/parity.json` must match.

use rig_pack::{Gate, Pack, Query, Tier};
use serde::Deserialize;

#[derive(Deserialize)]
struct ParityFile {
    pack: serde_json::Value,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    query: Query,
    expected: Option<Expected>,
}

#[derive(Debug, Deserialize)]
struct Expected {
    tps: f64,
    low: f64,
    high: f64,
    tier: String,
}

fn close(got: f64, want: f64) -> bool {
    got == want || (got - want).abs() <= 1e-9 * want.abs()
}

#[test]
fn parity_with_python_reference() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/parity.json");
    let file: ParityFile = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(file.cases.len(), 21, "parity file must hold 21 cases");

    let pack = Pack::from_slice(&serde_json::to_vec(&file.pack).unwrap()).unwrap();
    let gate = Gate::default();

    for (i, case) in file.cases.iter().enumerate() {
        let got = pack.query(&case.query, &gate);
        match &case.expected {
            None => assert!(got.is_none(), "case {i}: expected null, got {got:?}"),
            Some(e) => {
                let got = got.unwrap_or_else(|| panic!("case {i}: expected {e:?}, got null"));
                let tier = match got.tier {
                    Tier::Measured => "measured",
                    Tier::Estimated => "estimated",
                };
                assert_eq!(tier, e.tier, "case {i}: tier");
                assert!(
                    close(got.tps, e.tps),
                    "case {i}: tps {} vs {}",
                    got.tps,
                    e.tps
                );
                assert!(
                    close(got.low, e.low),
                    "case {i}: low {} vs {}",
                    got.low,
                    e.low
                );
                assert!(
                    close(got.high, e.high),
                    "case {i}: high {} vs {}",
                    got.high,
                    e.high
                );
            }
        }
    }
}
