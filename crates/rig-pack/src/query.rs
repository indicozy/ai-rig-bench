//! Query lookup: measured cells first, then the regression behind the hide gate.

use serde::Deserialize;

use crate::canon::{canon_api, canon_gpu, depth_bucket, fa_level, model_id};
use crate::pack::{Cell, Coefficient, Pack};

/// What the caller asks for. Field meanings follow the "Query" table in the schema doc.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Query {
    /// Raw GPU name, canonicalised before lookup.
    pub gpu: String,
    /// Raw backend string, canonicalised with `canon_api`.
    pub backend: String,
    /// llama-bench family, lower-cased before use.
    pub model_family: String,
    /// Model size in billions of parameters.
    pub params_b: f64,
    /// Model file size in bytes.
    pub model_bytes: u64,
    /// Quant bucket, upper-cased before use.
    pub quant: String,
    /// `tg` or `pp`.
    pub test_kind: String,
    /// Context depth in tokens. `None` or 0 means bucket 0.
    #[serde(default)]
    pub depth: Option<u32>,
    /// Flash attention. `None` means unknown.
    #[serde(default)]
    pub fa: Option<bool>,
    /// Token count. `None` means 128 for `tg` and 512 for `pp`.
    #[serde(default)]
    pub tokens: Option<u32>,
}

/// Hide gate for regression estimates. Measured cells are never gated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gate {
    /// Estimates are hidden when `max(mdape_kind, mdape_api) > threshold`.
    pub threshold: f64,
}

impl Default for Gate {
    fn default() -> Self {
        Gate { threshold: 0.35 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Measured,
    Estimated,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeedEstimate {
    pub tps: f64,
    pub low: f64,
    pub high: f64,
    pub tier: Tier,
    /// Measured: rows in the cell. Estimated: training rows of the regression.
    pub n: u64,
    /// Measured: newest row date (`YYYY-MM-DD`). Estimated: `None`.
    pub newest: Option<String>,
    /// Free-text note. Estimated: the MdAPE used for the interval.
    pub note: Option<String>,
}

impl Pack {
    /// Answer a speed query. `None` means no estimate; the caller falls back to its own.
    pub fn query(&self, q: &Query, gate: &Gate) -> Option<SpeedEstimate> {
        let gpu = canon_gpu(&q.gpu);
        let api = canon_api(&q.backend);
        let model = model_id(&q.model_family, q.params_b);
        let quant = q.quant.to_uppercase();
        let tokens = tokens_for(q);
        let depth_b = depth_bucket(q.depth);

        if let Some(cell) = pick_cell(
            &self.cells,
            &gpu,
            &api,
            &model,
            &quant,
            &q.test_kind,
            tokens,
            depth_b,
            q.fa,
        ) {
            return Some(SpeedEstimate {
                tps: cell.tps_median,
                low: cell.tps_p25,
                high: cell.tps_p75,
                tier: Tier::Measured,
                n: cell.n_rows,
                newest: cell.newest_date.clone(),
                note: None,
            });
        }

        let coef = self.coefficients.get(&q.test_kind)?;
        let m_kind = self
            .backtest
            .regression
            .by_test_kind
            .iter()
            .find(|r| r.group == format!("test_kind={}", q.test_kind))?
            .mdape?;
        let m_api = self
            .backtest
            .regression
            .by_api
            .iter()
            .find(|r| r.group == format!("api={api}"))?
            .mdape?;
        if m_kind.max(m_api) > gate.threshold {
            return None;
        }

        let size_gib = q.model_bytes as f64 / 2f64.powi(30);
        let row = [
            ("gpu_config", gpu),
            ("api", api),
            ("depth_b", depth_b.to_string()),
            ("fa", fa_level(q.fa).to_string()),
        ];
        let tps = predict(coef, size_gib, &row)?;
        Some(SpeedEstimate {
            tps,
            low: tps / (1.0 + m_kind),
            high: tps * (1.0 + m_kind),
            tier: Tier::Estimated,
            n: coef.n_rows,
            newest: None,
            note: Some(format!("regression {} (MdAPE {m_kind:.4})", q.test_kind)),
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_cell<'a>(
    cells: &'a [Cell],
    gpu: &str,
    api: &str,
    model: &str,
    quant: &str,
    test_kind: &str,
    tokens: u32,
    depth_b: u32,
    fa: Option<bool>,
) -> Option<&'a Cell> {
    let candidates: Vec<&Cell> = cells
        .iter()
        .filter(|c| {
            c.gpu_config == gpu
                && c.api == api
                && c.model_id == model
                && c.quant == quant
                && c.test_kind == test_kind
                && c.tokens == tokens
                && c.depth_b == depth_b
        })
        .collect();
    match fa {
        Some(_) => {
            let want = fa_level(fa);
            candidates.into_iter().find(|c| c.fa == want)
        }
        None => {
            for pref in ["1", "0"] {
                if let Some(c) = candidates.iter().copied().find(|c| c.fa == pref) {
                    return Some(c);
                }
            }
            candidates
                .into_iter()
                .min_by(|a, b| b.n_comments.cmp(&a.n_comments).then(a.fa.cmp(&b.fa)))
        }
    }
}

/// Default token count for a test kind: 128 for `tg`, 512 for `pp`, unless the query sets one.
pub(crate) fn tokens_for(q: &Query) -> u32 {
    q.tokens.unwrap_or(match q.test_kind.as_str() {
        "pp" => 512,
        _ => 128,
    })
}

/// Regression prediction, `None` on an unseen level. Formula from the schema doc.
fn predict(coef: &Coefficient, size_gib: f64, row: &[(&str, String)]) -> Option<f64> {
    let mut logp = coef.intercept + coef.log_size_slope * (size_gib / coef.reference_size_gib).ln();
    for (field, value) in row {
        if coef.references.get(*field) == Some(value) {
            continue;
        }
        let known = coef
            .levels
            .get(*field)
            .is_some_and(|levels| levels.iter().any(|l| l == value));
        if !known {
            return None;
        }
        logp += coef.terms.get(&format!("{field}={value}"))?;
    }
    Some(logp.exp())
}
