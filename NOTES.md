# Notes: method details and diagnostics

The longer version of the README: the full method, the checks behind each result, and all four
example item-weeks. References are listed in the [README](README.md#references).

## Item selection

- **Items shown:** 10 items, picked automatically by a rule that is printed and saved in
  `outputs/selected_items.csv`. Only the last 365 training days count, and only days after the item's
  first sale.
  - 5 **high-volume** items: the highest mean daily sales among items with no zero run longer than
    3 days. In an item selling 20–40 units a day, a longer run of zeros is more likely a stockout than an
    absence of demand. The selected items sell 23–43 units a day.
  - 5 **intermittent** items: a zero-sales share between 0.60 and 0.85, no zero run longer than 28 days,
    and at most 2 per department. These sell about 1 unit a day, with zero sales on 60–69% of days.

## Method in detail

1. **Preparation** (`src/01_prepare.py`, PySpark in local mode). Filters to CA_1, unpivots the wide file to
   one row per item and day, and joins calendar features: weekday, month, event and SNAP day. It adds lag
   features that all look back at least 28 days: lag 28, lag 35, and rolling means over 7 and 28 days ending
   28 days back.
2. **Forecast** (`src/02_forecast.py`). One LightGBM model with a Tweedie objective (variance power 1.1),
   trained on all CA_1 items. Item, department and event are categorical features. Because every lag is
   28 days or more, the 28-day test window is forecast in one pass, with no recursion.
   - **Fit A** trains on days before d_1830. It uses d_1830–d_1857 for early stopping only (73 trees), and
     d_1858–d_1913 (56 days) for validation metrics and for estimating the dispersion.
   - **Fit B** trains on all days before the test window with the same settings and number of trees, and
     produces the test forecasts.
3. **From means to distributions.** Each day's predicted mean μ becomes a negative binomial with
   variance μ + μ²/k.
   - k is estimated per item by method of moments on fit A's out-of-sample residuals.
   - It is shrunk toward a pooled value for items with similar volume (deciles of mean predicted sales,
     across departments). The weight on the item's own estimate is m/(m + 50), where m is the expected
     number of units in the window.
   - It is clipped to k between 0.5 and 1000. Three intermittent items sit on the k = 0.5 cap (see
     Limitations).
4. **Sample paths.** 1,000 paths of 28 days per item, with a fixed seed and one random stream per item.
   Daily draws are independent given the predicted means, a simplification discussed under Calibration
   results. All charts and probabilities come from these paths.
5. **Stock levels** (`outputs/stock_levels.csv`). For each item and test week there is a stock level s.
   The question each chart should answer is P(7-day total > s), computed from the 1,000 paths.
   - s is a whole number, and a multiple of 5 for high-volume items.
   - It is chosen so that the probability is close to a target that cycles through 0.20, 0.35, 0.50,
     0.65 and 0.80 by item and week, and always between 0.1 and 0.9. That avoids questions whose answer
     is almost certainly 0 or 1.
6. **Evaluation** (`src/03_evaluate.py`). Coverage of the 50% and 95% bands on the test window, for daily
   values and 7-day totals. Each coverage is compared with the model's own expected coverage, because
   demand is a count. Also a randomized PIT for count data (see Czado et al. 2009, who propose a
   nonrandomized alternative), MAE and RMSSE of the predicted mean, and a weekly variance
   ratio that checks the independent-days assumption on the validation window.
7. **Charts** (`src/04_charts.py`). Fan chart and dotplot in Altair, HOPs in Plotly. Every chart marks
   the actual outcome in black, and a daily fan chart is added for context. The script also records what
   each chart shows as a number (`outputs/chart_probabilities.csv`). It builds `docs/index.html`, a static
   gallery of all charts for every item-week, which can be served by GitHub Pages from `docs/`. The charts
   load Vega and Plotly from a CDN, so the gallery needs an internet connection.

## What the dotplot and HOPs can show

**What each chart can resolve.** The dotplot shows the probability in 5% steps (20 dots). HOPs show it in
2% steps (50 frames). The 50 frames are a random subset, so the share of frames above the stock level can
differ from the 1,000-sample probability. Over the 40 item-weeks the difference averages 0.065 and reaches
0.22, against at most 0.025 for the dotplot. The fan chart has no fixed resolution: the probability has
to be read off the bands. For every item-week, `outputs/chart_probabilities.csv` records the probability
from all 1,000 paths next to the share the dotplot shows (20 dots) and the share the HOPs show
(50 frames). Even a reader who counts perfectly gets the chart's share, not the forecast's probability.

**Two item-weeks where 50 HOPs frames are far from P.** With 50 random frames, the sampling SD is
√(P(1−P)/50), about 0.06–0.07. Two item-weeks are more than 3 SD away: FOODS_3_714 week 1 (frames 0.64 vs
P = 0.83, −3.6 SD) and HOBBIES_1_161 week 4 (0.44 vs 0.22, +3.8 SD). The three probabilities use the same
strict definition (total > stock level), and the script asserts this for every item-week, including on
the values drawn in the 50 HOPs frames. The stored samples reproduce exactly from the seed. The unusual
part is confined to sample paths 0–49 of the fixed seed, which are the ones the HOPs show: the other 19
blocks of 50 paths look ordinary. Over the 40 item-weeks the gaps have an SD of 1.40 in SD units, where
about 1 is expected, and none of 200 other seeds produced a spread that large.

The largest gaps also seem to share a sign within a week: week 4 has +3.8, +2.3 and +2.1, and week 3 has
−2.5 and −2.8. That pattern would appear if the items reused one random stream, so path j of every item
would get the same underlying draws. They do not. Each item has its own stream, from
`np.random.default_rng([0, i])` with the item's index i. In paths 0–49, the standardized daily draws of
different items are uncorrelated: the mean item-pair correlation is 0.006, all 45 pairs lie between −0.05
and 0.05, and the noise SE is about 0.03. The weekly sums are uncorrelated too (mean 0.014). The weekly
means of the gaps differ somewhat (one-way ANOVA p = 0.03). The pattern was noticed after looking at the
table, though, and with no shared stream behind it, it is most likely chance. We found no coding error, so
this is best read as an unusual draw. The frames were pre-specified as the first 50 paths and are kept,
because choosing new frames after seeing the gaps would be a post-hoc choice. The gaps are a property of
HOPs with 50 random frames, not of reading. A viewer of HOBBIES_1_161 week 4 who counts every frame
correctly still sees 0.44 where the forecast says 0.22. Gaps this large are rare, but nothing in a
50-frame HOP prevents them.

## All four example item-weeks

The examples are chosen by fixed rules, saved in `outputs/readme_examples.csv`. A **miss** is the item-week
per group whose actual 7-day total is farthest outside the 50% band. A **typical** week is the item-week
per group whose actual total is closest to the median of its sampled totals. The misses were picked *because*
they are misses, to make the weekly overconfidence visible. They are not representative weeks.

**Miss, high-volume: FOODS_3_064, week 1.** Actual 203; 50% band 141–165.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/FOODS_3_064_w1_fan.png) | ![](figures/FOODS_3_064_w1_dotplot.png) | ![](figures/FOODS_3_064_w1_hops.gif) |

**Miss, intermittent: HOBBIES_2_129, week 4.** Actual 21; 50% band 6–12.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/HOBBIES_2_129_w4_fan.png) | ![](figures/HOBBIES_2_129_w4_dotplot.png) | ![](figures/HOBBIES_2_129_w4_hops.gif) |

**Typical, high-volume: FOODS_3_252, week 1.** Actual 267; median of the sampled totals 269.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/FOODS_3_252_w1_fan.png) | ![](figures/FOODS_3_252_w1_dotplot.png) | ![](figures/FOODS_3_252_w1_hops.gif) |

**Typical, intermittent: HOBBIES_1_161, week 4.** Actual 7; median of the sampled totals 7.

| fan chart | quantile dotplot | HOPs |
|---|---|---|
| ![](figures/HOBBIES_1_161_w4_fan.png) | ![](figures/HOBBIES_1_161_w4_dotplot.png) | ![](figures/HOBBIES_1_161_w4_hops.gif) |

The animated HOPs for every item-week are in `figures/*_hops.html` and in the gallery (`docs/index.html`).

## Daily bands

A conventional daily fan chart over the 28 test days. It is not part of the comparison. Daily actuals fall inside the bands about as often as the model expects (see Calibration in full),
but in some weeks most days fall on the same side of the median (week 1 below: all 7 days above). Days
that move together make the weekly totals more variable than independent draws allow, which is what the
weekly variance ratio picks up. Daily fan charts for all 10 items are in `figures/*_daily_fan.png`.

![daily fan chart, FOODS_3_064](figures/FOODS_3_064_daily_fan.png)

## Design analysis in full

This section is a design analysis, not a study result. It describes what each chart makes available for
the question "P(7-day demand > stock level)?" in the 40 item-weeks used here, with numbers from
`outputs/chart_probabilities.csv` and the sample paths. Whether readers actually do better with one chart
than another would need a user study (see Future work in the README).

| | fan chart (cumulative) | quantile dotplot | HOPs |
|---|---|---|---|
| How P is read | where the stock line crosses the bands on day 7, interpolating between band edges | count the dots right of the line, × 5% | judge how often the frames end above the line |
| Resolution | exact only at 7 band edges (2.5, 10, 25, 50, 75, 90, 97.5%) | 5% steps | 2% steps, but the 50 frames are a random subset |
| Shown vs 1,000-sample P (40 item-weeks) | no subset; error comes from interpolation | at most 0.025 off | mean 0.065, max 0.22 off; more than 0.10 in 9 of 40 |
| Timing within the week | yes | no | yes, one week at a time |
| Tails beyond 2.5% / 97.5% | the 95% band edge only | not shown | at their frequency, if a tail frame comes up |
| Static, printable | yes | yes | no (GIF or browser animation) |

**Fan chart.** Good: it is familiar, and it shows the centre, the spread and how demand builds up over the
week, all from the full set of paths. Bad for this question: the probability has to be interpolated. In
24 of the 40 item-weeks the stock line falls inside the 50% band on the last day. Read strictly, the
bands then only say that P is between 0.25 and 0.75. In the other 16 the line falls in the 80% band, so P
is between 0.10 and 0.25 or between 0.75 and 0.90. Only 7 of the 40 probabilities lie within 0.03 of a
band edge. A precise answer therefore needs an interpolation the chart does not support, and readers may
interpolate linearly between quantiles that are not evenly spaced in probability. The cumulative bands on
days 1–6 also answer a different question ("how much by Thursday?"), which could be confused with the
weekly total.

**Quantile dotplot.** Good: it turns the question into counting. The number of dots right of the line,
times 5%, is never more than 0.025 from the 1,000-sample probability, and the script asserts that the
count matches the quantiles. In earlier studies, quantile dotplots reduced the variance of people's
probability estimates by about 1.15 times compared with density plots (Kay et al. 2016) and improved
decisions in a transit task, with CDFs performing nearly as well (Fernandes et al. 2018). Bad: the resolution is 5%. Counting up to 17 dots, as some item-weeks require, takes effort. The days of the week disappear,
and so does anything beyond the outer 2.5%. The actual 7-day total fell outside all 20 dots in 4 of the
40 item-weeks, against about 2 expected. Someone who sees only the forecast cannot tell from the dots
that such weeks were possible.

**HOPs.** Good: each frame is one concrete possible week, with no statistical notation and with the day
pattern included. In earlier studies, HOPs led to much more accurate judgments than error bars and
violin plots about two or three quantities, but accuracy was similar across all three for most questions
about a single quantity (Hullman, Resnick and Adar 2015). HOPs also helped untrained observers judge
trends in ambiguous data (Kale et al. 2019). The stock question concerns a single quantity, so neither
result shows that HOPs help with it. Bad: estimating P means counting or judging frames over time. One loop takes
20 seconds, and the estimate depends on memory and attention. Even a perfect counter gets
the share in the 50 frames shown, not the forecast's probability. Here that share is more than 0.10 away
in 9 of 40 item-weeks, and 0.22 away in one (see "Two item-weeks where 50 HOPs frames are far from P"
above). The animation can't be printed, and it may be a problem for readers who are sensitive to motion.

**All three charts inherit the forecast's weekly overconfidence.** For high-volume items the weekly
spread is probably too narrow (see Calibration in full). That makes every chart look more certain than
the data justify, and no chart reveals it to someone who sees only the forecast. The examples above make
it visible only because they mark the actual outcome.

## Calibration in full

Test window d_1914–d_1941; 10 items, 28 days and 4 weeks each. The bands are central intervals of the
1,000 sample paths, with inclusive bounds. Demand is a count, so a perfect model would not cover exactly
50% or 95%. Each coverage below is therefore shown next to the model's own expected coverage. Full
tables: `outputs/calibration.csv`, `outputs/coverage_by_item.csv`, `outputs/pit.csv`.

| scale | group | n | 50% band: observed (model expected) | 95% band: observed (model expected) |
|---|---|---|---|---|
| daily | high-volume | 140 days | 0.51 (0.54) | 0.94 (0.96) |
| daily | intermittent | 140 days | 0.84 (0.80) | 0.99 (0.98) |
| 7-day total | high-volume | 20 weeks | 0.25 (0.51) | 0.85 (0.95) |
| 7-day total | intermittent | 20 weeks | 0.75 (0.57) | 0.95 (0.97) |

**Daily values.** Observed coverage is close to the model's expected coverage in both groups, within
sampling error. For the high-volume items, all 9 daily misses of the 95% band (6.4% of 140 days) fall
below the interval and none above. On their worst days these items sold less than the model allowed for.

**High-volume 7-day totals.** This is the one clear miss. Only 5 of 20 weeks fall inside the 50% band,
against about 10 expected (95% Wilson interval for the observed share: 0.11–0.47). Two explanations fit
the data, and with 20 weeks we cannot separate them:

1. *Independent daily draws.* The sample paths have no shared week-level shocks, so the weekly totals
   vary less than real weeks do and the weekly bands are too narrow.
2. *Over-forecasting.* Two of the five items were over-forecast in the test window: FOODS_3_587 by 19%
   and FOODS_3_714 by 24% (`outputs/point_accuracy.csv`). In 10 of the 20 weeks the actual total was
   below the 50% band, against 5 above.

A check before the test window points in the direction of (1). On the k window (d_1858–d_1913, 8
non-overlapping weeks per item, fit A's predictions), we compare each week's residual sum with the
variance the model implies if days are independent (`outputs/weekly_variance_ratio.csv`). Pooled over the
five high-volume items, the observed weekly residual variance is **1.65 times** the model-implied variance
(rough 95% interval 1.12–2.71; 1.80 after removing each item's mean weekly residual). Taken at face value, the
real weekly standard deviation would be about 30% larger than the model's (√1.65 ≈ 1.28). The per-item ratios range from 0.56 to 3.14, with intervals
that mostly include 1, and two items (FOODS_3_064 and FOODS_3_587) drive most of the pooled value. k was
fitted on these same daily residuals, so the daily variance matches by construction. A ratio above 1
therefore points at correlation between days of the same week, not at the daily dispersion. The interval
assumes roughly normal weekly residuals, and with 40 weeks it should be read as an indication, not an
estimate.

**Intermittent items** are covered at or above the model's expected rate on both scales, including the
three items whose k sits on the overdispersion cap (daily 50%: 0.87, expected 0.80, n = 84 days). There is
no sign that k = 0.5 is wrong in either direction, but the sample is too small to show it is right.

## Limitations in full

- **Independent daily draws.** Sample paths draw each day independently given the predicted mean, so the
  uncertainty of multi-day totals (the 7-day totals behind the stock questions) is probably understated:
  there are no shared week-level shocks. On the k window, the high-volume items' weekly residual variance is
  about 1.65 times what independent days imply (see Calibration in full).
- **Stockouts stay in the training data of the global model.** Stockout-like items are excluded from the
  10 selected items (high-volume: no zero run longer than 3 days; intermittent: none longer than 28 days),
  but the LightGBM model is trained on all CA_1 items, and their stockout days remain in its training
  data as zero sales. This pulls predicted means down a little and adds spurious zeros to the residuals
  that the dispersion pools are estimated from.
- **Dispersion is estimated on 56 days.** k comes from fit A's out-of-sample predictions on d_1858–d_1913.
  For intermittent items this is a short sample: a few spike days can dominate the moment estimate, so k is
  shrunk toward a volume-decile pool and clipped to [0.5, 1000]. Items whose k sits on a clip limit are
  flagged in `outputs/dispersion.csv` (`hit_clip`); for them the limit, not the data, sets k.
- **Three intermittent items sit on the overdispersion cap (k = 0.5).** HOBBIES_1_408, HOBBIES_1_161 and
  HOBBIES_2_124 have raw moment estimates of k = 0.11–0.21. These come from recurring days with 10–17 units
  against a predicted mean of about 1–2: 7 to 12 such days per item in the last 365 training days, of
  which 1 to 4 fall in the k window. Only 1 of the 27 is on a calendar event and 11 are SNAP days
  (`outputs/spike_days.csv`). The cap is a pre-specified rule and is kept. As a sensitivity check, the
  uncapped shrunk k (0.21–0.31) changes P(7-day demand > stock level) by −0.16 to +0.03 across these items'
  12 item-weeks, with a median absolute change of 0.03 and 3 of 12 changes larger than 0.1
  (`outputs/k_sensitivity.csv`). For these items, P(demand > stock level) and the charts therefore depend
  noticeably on the k rule, by up to about 0.15.
- **Fit A is staler than fit B.** Fit A's training ends at d_1829, so its predictions on the k window are
  29–84 days after its last training day, while fit B's test predictions are 1–28 days after. If anything,
  this makes k slightly too low (dispersion too high), which errs toward wider intervals.
