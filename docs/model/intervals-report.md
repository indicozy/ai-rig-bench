# Intervals report (pack v1.1, T6; depth pooling T6b)

The `intervals` key of `data/pack/pack-v1.1.json` (format in `docs/model/pack-schema.md`, section "Intervals").
Residual `r = ln(actual / predicted)` of the v1.1 point estimate on held-out rows: grouped 10-fold (seen GPUs)
and leave-one-GPU-out (unseen GPUs). The band is `tps*exp(q10)..tps*exp(q90)`.

Coverage is out of fold: each fold or GPU is counted against the quantiles of the other folds or GPUs in the
same tier. The 80% claim holds when coverage80 is between 0.72 and 0.88 and n is at least 60.

| tier | n | coverage n | coverage80 | coverage50 | subset_n | subset_coverage80 | usable |
|---|---|---|---|---|---|---|---|
| dense_seen | 1821 | 1821 | 0.7957 | 0.5019 | - | - | yes |
| depth_seen (pooled with dense_seen) | 1843 | 1843 | 0.7965 | 0.5014 | 22 | 1.0000 | yes |
| moe_seen | 116 | 116 | 0.8017 | 0.3362 | - | - | yes |
| dense_unseen | 1816 | 1816 | 0.7891 | 0.5028 | - | - | yes |
| depth_unseen (pooled with dense_unseen) | 1838 | 1838 | 0.7889 | 0.4984 | 22 | 0.8636 | yes |
| moe_unseen | 116 | 116 | 0.5948 | 0.3793 | - | - | no |

Depth tiers alone (T6, 22 rows each) were not usable: depth_seen had no out-of-fold rows (one fold only) and
depth_unseen covered 0.0909. They are now pooled with the dense tier of the same seen/unseen (`pooled_from`).
Gates: pooled n >= 60, coverage80 in [0.72, 0.88], subset_coverage80 >= 0.65.

Reading the table:

- Only the dense tiers have enough rows and stable coverage. Dense seen and dense unseen both land near 0.80 for the 80% band.
- MoE seen passes the 80% gate, but its 50% band is wide (0.34 against an ideal of 0.50), so the 80% band is the only claim to make.
- MoE unseen fails: the leave-one-GPU-out MoE residuals are much wider than the seen ones, so no range is shown for an unseen GPU running a MoE model.
- Depth tiers are too thin alone (22 rows each). Pooled with the dense tier they become measurable: the 22 seen depth rows sit in one fold, so each is scored against the other folds' pooled residuals (dense rows only). Their subset coverage is 1.0 on 22 rows, so treat it as weak evidence.
- The pooled depth band is almost the dense band (22 of about 1840 rows). It is a usable range for depth rows, not a separate depth calibration.

Real numbers come from `build_v1_1` on the v1.1 corpus (7132 rows, sha256 `e84aa8e8`). The T6 pack before pooling is kept as `data/pack/pack-v1.1-2026-12-20-t6.json`. Rebuild with
`cd model && uv run python -m airig_model build --pack-version 1`.
