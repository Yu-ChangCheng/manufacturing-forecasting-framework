# Three experiments in monthly demand forecasting

## 1. Does learning a seasonal correction help?

**Runnable now.** CycleNet learns a repeating cycle and models the residual. Here we test a simpler, CPU-friendly question. If two ridge regressions see the same sales history, does giving one of them last year's quantity as a starting forecast improve its predictions? The seasonal reference in this experiment is observed sales from the corresponding month a year earlier. CycleNet learns its cycle during training. [CycleNet, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/bfe7998398779dde03cad7a73b1f81b6-Abstract-Conference.html)

In **Models to test**, select **Direct ridge** and **Seasonal residual ridge**. Both pool 24-month windows across items, divide quantities by the mean of the last 12 months (with a floor of one unit), use ridge penalty 1 with an intercept, and refit separately at each origin and horizon. Direct ridge predicts the normalized target. Residual ridge predicts the normalized difference from the seasonal reference and adds that reference back. Both convert estimates back to units and clip at zero.

Install the package with `python -m pip install -e .`, then run from the repository root:

```sh
python scripts/compare_horizons.py --data examples/synthetic_rf_demo.csv --output outputs/seasonal-experiment.csv
python scripts/compare_horizons.py --data examples/hf_car_parts_sample.csv --output outputs/car-parts-experiment.csv
```

The runner holds the target item-months fixed across the 1-, 3-, and 6-month horizons. The table shows weighted absolute percentage error (WAPE). Smaller is better.

| Sample | Months ahead | Same month last year | Direct ridge | Residual ridge | Random Forest |
|---|---:|---:|---:|---:|---:|
| Seasonal demo | 1 | 10.52% | 7.92% | 7.95% | 9.50% |
| Seasonal demo | 3 | 10.52% | 7.82% | 7.87% | 10.23% |
| Seasonal demo | 6 | 10.52% | 7.80% | 8.05% | 10.50% |
| Car parts | 1 | 122.58% | 77.99% | 78.08% | 86.33% |
| Car parts | 3 | 122.58% | 86.18% | 87.41% | 82.26% |
| Car parts | 6 | 122.58% | 105.89% | 105.21% | 98.10% |

The seasonal demo covers six fictional items and six target months from July through December 2025. The public car-parts subset covers five items and six target months from October 2001 through March 2002. The seasonal correction produced little change relative to direct ridge. On car parts, the lower-error choice among these four methods changed from direct ridge at one month to Random Forest at three and six months. These short windows invite replication on fresh periods. The car-parts source replaced missing observations with zeros. [Data provenance](public-data.md)

## 2. Does the best model change with the planning decision?

**Runnable now.** The TIME benchmark organizes evaluation around forecasting tasks and operational constraints. Here the short-lead decision is replenishment next month, while the long-lead decision is setting a purchasing plan six months ahead. The hypothesis is that choosing a model on one-month results can mislead the purchasing team. [Qiao et al., ICML 2026](https://proceedings.mlr.press/v306/qiao26g.html)

Run the commands above on an eligible monthly history. In the app, choose each horizon with the same number of past dates. Open **Error analysis**, choose a model, and inspect the signed reduction in absolute error for each item. Positive units mean the model missed by fewer units in total than the seasonal reference. Summing signed forecast errors instead would let over- and underforecasting cancel.

For a follow-up study, fix item membership and the evaluation period before looking at rankings. Shortlist methods on an earlier period, freeze the choice, then score it on a later untouched period. Report the change in overall WAPE, signed bias, and how many items improved. A single high-volume item can drive a pooled gain.

## 3. Can a pretrained model improve forecasts for short-history items?

**Proposed external-model experiment.** Chronos-2 shares information across grouped series during inference. Test whether grouping related products improves short-history forecasts compared with giving the same pretrained model one item at a time. [Chronos-2, 2025 preprint](https://arxiv.org/abs/2510.15821)

Freeze the model version, grouping rule, origin dates and context lengths before scoring. Compare ungrouped inference, related-item groups and randomly shuffled groups against direct ridge and seasonal naïve. Use only observations available at each origin. For the local comparators, start with items that have enough history to produce training windows. Evaluate shorter series separately and disclose which models can issue forecasts.

Use the public or authorized data in your own model environment. Save point forecasts as `origin_month,target_month,item_id,forecast_qty`. Import each variant through **Optional: compare a forecast saved by your team**. Keep exactly the same item-months in every export and check the match counts. Report WAPE, bias, forecast count and runtime per variant. If training-data overlap is unknown, record that limitation and repeat on observations collected after the model release. The current app supplies the comparison and scoring workflow. Running Chronos-2 requires a separate inference environment.
