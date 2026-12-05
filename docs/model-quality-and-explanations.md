# M5 model quality and explanations

## Backtest results

Run the evaluation with:

```bash
python -m scripts.run_backtest
```

The script compares the weekly seasonal-naive baseline with Poisson LightGBM
on three rolling 28-day folds. Each fold contains 500 series and 14,000
forecasts per model. The checked-in evaluation configuration loads the first
500 California series; inspection of the evaluated IDs shows that they all
belong to store `CA_1`. This is a pipeline check, not a representative result
for all stores or all 30,490 M5 series.

Mean of the three fold-level metrics:

| Metric | LightGBM | Seasonal naive | Better result |
| --- | ---: | ---: | --- |
| MAE (sales/day) | 1.010 | 1.164 | LightGBM |
| RMSE (sales/day) | 2.283 | 2.962 | LightGBM |
| WAPE | 96.643% | 111.401% | LightGBM |
| sMAPE | 150.237% | 80.458% | Seasonal naive |
| MASE | 1.097 | 1.104 | Nearly tied; seasonal naive wins 2 of 3 folds |
| False-positive rate on zero-demand days | 100.000% | 27.128% | Seasonal naive |

These are averages of per-fold scores, not scores calculated from pooled
predictions. The full fold-level output, including cutoffs, is written to
`data/backtest_summary.csv`.

### Why LightGBM sMAPE is high

Between 61.6% and 62.4% of holdout observations in each fold have zero sales.
LightGBM predicts a positive expected value for every one of those
zero-demand observations. Under the implemented sMAPE formula, an actual of
zero with any positive forecast scores exactly 200%; this drives the overall
sMAPE to about 150% in every fold. The seasonal baseline predicts zero on
roughly 72.9% of those zero-demand observations, so it scores better on sMAPE.

The pattern is consistent across the 500 series, not isolated to one outlier:
per-series sMAPE medians for LightGBM are 161.9%–162.8% across folds, and the
90th percentiles are 193.1%–196.5%. The seasonal-naive per-series medians are
85.7%–87.2%. This is consistent with the zero-day false positives affecting
most series.

The high sMAPE is therefore a real penalty for false-positive demand forecasts,
not evidence of an arithmetic or fold-aggregation bug. However, sMAPE alone is
not a sufficient ranking metric for this zero-heavy dataset. Use MAE and RMSE
for error in sales units, WAPE for aggregate volume-weighted error, and MASE
for comparison against the weekly seasonal baseline. Keep sMAPE as a secondary
measure and report the zero-demand false-positive rate alongside it.

On this limited sample LightGBM wins MAE, RMSE, and WAPE, but the baseline
performs substantially better on zero-demand days and sMAPE; MASE is nearly
tied. Do not claim that LightGBM is generally superior until the backtest uses
a stratified sample across stores and states (or the full dataset), and the
zero-demand behavior has been investigated.

## Per-forecast feature explanations

`src.explain.lightgbm.explain_lightgbm(model, feature_rows, top_n=3)` returns
one explanation per input row, with the expected demand, a feature-independent
baseline, a short summary, and the strongest feature attributions. `feature_rows`
must contain the same prepared model input columns used for prediction; extra
columns are ignored, and missing model columns produce an explicit error.

For the Poisson LightGBM model, the native LightGBM TreeSHAP contributions
decompose the prediction on the log-demand scale:

```text
log(predicted demand) = baseline log demand + sum(feature contributions)
```

The reported `impact_percent` for a feature is `100 * (exp(contribution) - 1)`.
The summary labels these as model attributions, not causal explanations.
Request all model features with `top_n` equal to the feature count if the
returned factors need to reconstruct the complete prediction; the default
top-three output is intended as a concise explanation.

The explanation helper is tested to reconstruct the model prediction from all
feature contributions. It is not yet wired into an API or user interface.
