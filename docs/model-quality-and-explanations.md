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
feature contributions. The prediction helper calls it for each forecast day;
the combined flow is not yet wired into an API or user interface.

## Fair comparison of saved training runs

Run:

```bash
python -m scripts.evaluate_saved_forecasts
```

The script discovers `data/m5_lightgbm_forecast*.csv` and compares the saved
28-day forecasts on the intersection of series and dates, so model runs are
scored against the same actual observations and seasonal-naive baseline. The
current artifacts have 500 series in common. It writes the results to
`data/saved_forecast_comparison.csv`. Use `--scope each` to score every artifact
on its full sample; those per-file scores are useful diagnostics but should not
be used to rank models trained/evaluated on different series. This scores
existing forecasts; it does not run additional rolling folds.

The saved runs vary the number of training series, not the LightGBM
hyperparameters. Their common-series results are:

| Training series | MAE | RMSE | WAPE | sMAPE | MASE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 1.017 | 2.268 | 98.506% | 149.776% | 1.102 |
| 1,000 | 1.025 | 2.272 | 99.292% | 149.258% | 1.129 |
| 2,500 | 1.033 | 2.267 | 100.021% | 148.856% | 1.175 |
| 3,500 | 1.036 | 2.271 | 100.331% | 148.617% | 1.202 |
| Seasonal naive | 1.154 | 2.917 | 111.730% | 82.467% | 1.158 |

The 500-series run has the best MAE, WAPE, and MASE on the shared set; the
2,500-series run has a marginally lower RMSE. All LightGBM runs have a 100%
false-positive rate on zero-demand days, and the seasonal baseline is much
better on sMAPE. The 3,500-series final model is selected for its wider
3,500-series coverage in the API/UI, not because it wins this accuracy
comparison. Treat the zero-demand behavior as a known product-quality issue.

For the saved 3,500-series forecast on its full 3,500-series sample, the
comparison is:

| Metric | LightGBM | Seasonal naive |
| --- | ---: | ---: |
| MAE (sales/day) | 1.209 | 1.384 |
| RMSE (sales/day) | 2.423 | 2.965 |
| WAPE | 81.324% | 93.143% |
| sMAPE | 134.256% | 89.496% |
| MASE | 1.127 | 1.161 |
| False-positive rate on zero-demand days | 100.000% | 35.697% |

This saved run has 3,500 series but covers only stores `CA_1` (3,049 series)
and `CA_2` (451 series). It is therefore wider than the original 500-series
run, but still does not represent every M5 store or state.

## Final model fit and future prediction

After selecting the model configuration, fit a final model using all observed
dates for the chosen series set:

```bash
python scripts/train_final_lightgbm.py \
  --max-series 3500 \
  --model-output data/m5_lightgbm_final_3500.joblib
```

This includes the 28 days previously held out for evaluation; it does not
change the reported holdout scores or expand the series sample. The final model
is a separate artifact from the holdout model.

Use the final artifact for future forecasts and per-day explanations:

```bash
python scripts/predict_demand.py \
  --unique-id FOODS_1_001_CA_1 \
  --horizon 28 \
  --model data/m5_lightgbm_final_3500.joblib \
  --max-series 3500
```

Only 7- and 28-day horizons are supported. Since the M5 calendar and observed
prices end on 2016-06-19, future rows use calendar-derived date features, the
last observed price, and absent event/SNAP indicators. These are explicit demo
assumptions, not observed future data. The command writes a forecast CSV and
an explanation JSON; it does not serve requests or provide an interactive UI.
