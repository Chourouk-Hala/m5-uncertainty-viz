# Showing forecast uncertainty: fan chart vs quantile dotplot vs hypothetical outcome plots (M5, store CA_1)

A small project on visualizing forecast uncertainty for a concrete decision. It shows three charts of the
same forecast (a fan chart, a quantile dotplot and hypothetical outcome plots, HOPs), and it checks the
calibration of the forecast behind them. This project compares the three charts analytically, using the
forecast's own probabilities.

**Main findings**

- Daily forecast bands are well calibrated, but weekly totals of the high-volume items are overconfident:
  only 5 of 20 weeks fall inside the 50% band.
- The quantile dotplot shows the forecast's probability most precisely: never more than 0.025 off.
- HOPs with 50 frames can mislead: the share of frames above the stock level is up to 0.22 away from the
  forecast's probability, and more than 0.10 away in 9 of 40 item-weeks.
- None of the charts reveals the forecast's weekly overconfidence.

Method details, diagnostics and all example item-weeks are in [NOTES.md](NOTES.md). All charts for
every item-week are in the gallery, `docs/index.html`.

## Question

A store manager has a stock level for one product and asks: *what is the probability that demand over the
next 7 days exceeds it?* Comparing an uncertain quantity with a threshold is also the setting of earlier
work on uncertainty displays for everyday decisions (Fernandes et al. 2018). Three charts answer it, all
drawn from the same 1,000 forecast sample paths:

1. a **fan chart** of cumulative demand over the week (50/80/95% bands, median);
2. a **quantile dotplot** of the 7-day total: 20 dots, each a 5% chance (Kay et al. 2016);
3. **hypothetical outcome plots**: one sample path per frame, 50 frames at 400 ms (Hullman, Resnick and
   Adar 2015; Kale et al. 2019).

## Data

Daily Walmart unit sales from the [M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition (Makridakis, Spiliotis and Assimakopoulos 2022; see also Makridakis et al. 2022 for the
uncertainty track). This project uses store CA_1 and makes its own forecast. The test window is the last
28 days, 25 Apr to 22 May 2016, as four weeks. The charts show 10 items picked by a fixed rule: 5
high-volume items (23–43 units a day) and 5 intermittent ones (about 1 unit a day, zero on 60–69% of
days). The raw data are not in the repository; see [data/README.md](data/README.md).

## Method

1. **Preparation** (`src/01_prepare.py`, PySpark): wide to long, calendar features, lags of 28 days or more.
2. **Forecast** (`src/02_forecast.py`): one LightGBM model (Tweedie) on all 3,049 CA_1 items. Each predicted
   mean becomes a negative binomial, with the dispersion k estimated per item on held-out days and shrunk
   toward items of similar volume. 1,000 sample paths per item. Each item-week gets a stock level whose
   probability of being exceeded is between 0.1 and 0.9.
3. **Evaluation** (`src/03_evaluate.py`): coverage of the 50% and 95% bands against the model's own expected
   coverage, randomized PIT (Czado et al. 2009), MAE and RMSSE.
4. **Charts** (`src/04_charts.py`): Altair and Plotly. Every chart marks the actual outcome in black.

## The three charts

**Miss, high-volume: FOODS_3_064, week 1.** Actual 203; 50% band 141–165.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/FOODS_3_064_w1_fan.png) | ![](figures/FOODS_3_064_w1_dotplot.png) | ![](figures/FOODS_3_064_w1_hops.gif) |

**Typical, intermittent: HOBBIES_1_161, week 4.** Actual 7; median of the sampled totals 7.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/HOBBIES_1_161_w4_fan.png) | ![](figures/HOBBIES_1_161_w4_dotplot.png) | ![](figures/HOBBIES_1_161_w4_hops.gif) |

Both were chosen by fixed rules (`outputs/readme_examples.csv`); the miss was picked because it is a miss.

### What each chart is good and bad at for this decision

A design analysis over the 40 item-weeks, not a study result. `outputs/chart_probabilities.csv` lists, for
each item-week, P from all 1,000 paths next to what the dotplot and the HOPs show.

| | fan chart (cumulative) | quantile dotplot | HOPs |
|---|---|---|---|
| How P is read | interpolate where the stock line crosses the day-7 bands | count dots right of the line, × 5% | judge how often frames end above the line |
| Shown vs 1,000-sample P | exact only at band edges | at most 0.025 off | mean 0.065, max 0.22 off |
| Timing within the week | yes | no | yes |
| Static, printable | yes | yes | no |

**Fan chart.** Familiar, and it shows how demand builds up over the week, but P has to be interpolated. In
24 of 40 item-weeks the stock line is inside the 50% band, so the chart only says P is between 0.25 and
0.75.

**Quantile dotplot.** It turns the question into counting, at 5% resolution, but loses the days of the
week and the outer tails. In earlier studies, quantile dotplots reduced the variance of people's
probability estimates by about 1.15 times compared with density plots (Kay et al. 2016) and improved
decisions in a transit task, with CDFs performing nearly as well (Fernandes et al. 2018).

**HOPs.** Each frame is one concrete possible week, but reading P means counting frames over a 20-second
loop, and even a perfect count gives the share in the 50 frames shown, not the forecast's probability.
That share is more than 0.10 off in 9 of 40 item-weeks. Two item-weeks are more than 3 SD off;
checks found no coding error and no shared random stream between items (z-scores in
`outputs/chart_probabilities.csv`, checks in NOTES.md). In earlier studies, HOPs led to much more accurate judgments than error bars and
violin plots about two or three quantities, but accuracy was similar across all three for most questions
about a single quantity (Hullman, Resnick and Adar 2015). HOPs also helped untrained observers judge
trends in ambiguous data (Kale et al. 2019). The stock question concerns a single quantity, so neither
result shows that HOPs help with it.

All three charts inherit the forecast's weekly overconfidence (below), and none of them can show it.

## Calibration results

Coverage on the test window, next to the model's own expected coverage (counts never cover exactly 50%):

| scale | group | n | 50% band: observed (model expected) | 95% band: observed (model expected) |
|---|---|---|---|---|
| daily | high-volume | 140 days | 0.51 (0.54) | 0.94 (0.96) |
| daily | intermittent | 140 days | 0.84 (0.80) | 0.99 (0.98) |
| 7-day total | high-volume | 20 weeks | 0.25 (0.51) | 0.85 (0.95) |
| 7-day total | intermittent | 20 weeks | 0.75 (0.57) | 0.95 (0.97) |

Daily values are calibrated. High-volume weekly totals are not: 5 of 20 weeks fall in the 50% band
(Wilson 95% interval 0.11–0.47). Sample paths draw days independently, and before the test window the
weekly residual variance of these items was 1.65 times what independent days imply (rough 95% interval
1.12–2.71). Over-forecasting of two items may also contribute; 20 weeks cannot separate the two.

## Limitations

- Days are drawn independently, so uncertainty of weekly totals is probably understated.
- k comes from 56 days. Three intermittent items sit on the k = 0.5 cap; for their 12 item-weeks P changes
  by up to about 0.15 without the cap (`outputs/k_sensitivity.csv`).
- Stockout days of other items stay in the training data as zero sales.
- One store, 10 items, 4 weeks.

## Future work

A user study measuring how accurately people read P(demand > stock) from each chart, following the
evaluation practices surveyed by Hullman et al. (2019).

## How to reproduce

Python 3.11, Java 17+ (PySpark) and Chrome or Chromium (kaleido, for the GIFs). Versions are pinned in
`requirements.txt`. Times are for 8 cores and 16 GB of RAM.

```bash
python -m venv .venv
.venv/Scripts/activate              # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# put the Kaggle files in data/raw/ (see data/README.md)

python src/01_prepare.py            # ~2 min
python src/02_forecast.py           # ~1 min
python src/03_evaluate.py           # seconds
python src/04_charts.py             # ~2 min; --examples for the four README/NOTES examples only
```

Seeds are fixed and LightGBM runs in deterministic mode, so a rerun reproduces the same samples. On
Windows the parquet file is written through Arrow, so no winutils is needed. Run logs are in
`outputs/step*_log.txt`.

## References

- Kay, M., Kola, T., Hullman, J. R., & Munson, S. A. (2016). When (ish) is my bus? User-centered visualizations of uncertainty in everyday, mobile predictive systems. Proc. CHI 2016, 5092–5103. https://doi.org/10.1145/2858036.2858558
- Hullman, J., Resnick, P., & Adar, E. (2015). Hypothetical outcome plots outperform error bars and violin plots for inferences about reliability of variable ordering. PLOS ONE, 10(11), e0142444. https://doi.org/10.1371/journal.pone.0142444
- Fernandes, M., Walls, L., Munson, S., Hullman, J., & Kay, M. (2018). Uncertainty displays using quantile dotplots or CDFs improve transit decision-making. Proc. CHI 2018, Paper 144. https://doi.org/10.1145/3173574.3173718
- Kale, A., Nguyen, F., Kay, M., & Hullman, J. (2019). Hypothetical outcome plots help untrained observers judge trends in ambiguous data. IEEE TVCG, 25(1), 892–902. https://doi.org/10.1109/TVCG.2018.2864909
- Hullman, J., Qiao, X., Correll, M., Kale, A., & Kay, M. (2019). In pursuit of error: A survey of uncertainty visualization evaluation. IEEE TVCG, 25(1), 903–913. https://doi.org/10/gfn45q
- Czado, C., Gneiting, T., & Held, L. (2009). Predictive model assessment for count data. Biometrics, 65(4), 1254–1261. https://doi.org/10.1111/j.1541-0420.2009.01191.x
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I., & Winkler, R. L. (2022). The M5 uncertainty competition: Results, findings and conclusions. International Journal of Forecasting, 38(4), 1365–1385. https://doi.org/10.1016/j.ijforecast.2021.10.009
