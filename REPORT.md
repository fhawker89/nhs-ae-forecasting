# NHS A&E Attendance Forecasting

## Motivation

A&E departments plan staffing rotas, bed allocation and escalation procedures weeks to
months in advance, and those decisions are only as good as the demand forecast behind
them. Get the forecast wrong in one direction and a department is overstaffed against
attendances that never arrive; get it wrong in the other and it's caught short during a
genuine surge. This project builds and compares several standard forecasting approaches
for one core operational number - total monthly A&E attendances across England - and is
explicit about how much uncertainty to attach to the final forecast, rather than
presenting a single confident-looking line.

## Method

**Dataset.** [NHS England: A&E Attendances and Emergency Admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/),
the official monthly time series published by NHS England: total A&E attendances across
all NHS and independent sector providers, August 2010 to May 2026 (190 months). This
project forecasts the **total attendances** series only - the same file also breaks
attendances down by department type (Type 1 major A&E, Type 2 single-specialty, Type 3
minor injury units) and gives emergency admission counts, which are kept in the processed
CSV for reference but not modelled separately, since one well-evaluated target is more
useful here than several shallow ones.

**Split.** Chronological, not random: the last 12 months (June 2025 – May 2026) are held
out as a test set, and every model is trained only on the 178 months before that. A
random train/test split would let a model "see" months from after its supposed forecast
origin during training - not a situation a real forecast is ever in.

**Models compared.**
- *Seasonal naive*: forecasts each month as whatever the same calendar month did a year
  earlier. The minimum bar any more sophisticated model has to clear.
- *Holt-Winters*: additive exponential smoothing with trend and 12-month seasonality.
- *SARIMAX*: a (2,1,2)(0,1,1,12) seasonal ARIMA (order chosen by a small grid search over
  AIC), with a COVID-period exogenous flag (see below).
- *Gradient boosting*: a tree-based regressor on engineered lag and calendar features
  (last month's value, same-month-last-year value, a 3-month rolling average, a
  cyclical month-of-year encoding, and a linear time trend), forecast recursively -
  each month's prediction feeds into the next month's lag features, rather than using
  the true future values as inputs, which would make the evaluation unrealistically easy.

**Handling COVID.** England's national lockdown from 23 March 2020 collapsed attendances
by over 50% at the April 2020 trough, with a second, smaller dip in Jan/Feb 2021 during
the second lockdown (see the time series below) - a genuine one-off shock, not a change
in the underlying seasonal pattern. SARIMAX was given a binary "COVID period" regressor
(March 2020 – February 2021) so it can absorb that stretch as a level shift instead of
letting 11 months of collapsed demand distort its estimate of what a normal year looks
like. Holt-Winters has no equivalent mechanism and was left as-is, to make the value of
that adjustment visible in the results rather than assumed.

## Results

### The series itself

![Monthly A&E attendances time series](outputs/figures/ae_full_time_series.png)

Two things stand out before any modelling: a steady upward trend (from ~1.75M monthly
attendances in 2010 to ~2.4M by 2026, driven by population growth and rising demand for
urgent care), and the COVID-period collapse described above, which is why it's shaded
separately rather than treated as an ordinary low season.

### Seasonality is not what "winter pressure" headlines suggest

![Seasonal pattern by calendar month](outputs/figures/ae_seasonality.png)

The left panel (raw monthly totals, COVID months excluded) makes February look like the
quietest month of the year. That's a misleading read: February has 2–3 fewer days than
most other months, so part of its lower *total* is simply fewer days to accumulate
attendances on. Dividing by each month's actual day count (right panel) tells a different
story - day-to-day demand is actually lowest in **January and August**, and highest in
**May–July**. The "winter pressure" reported every year in the news is real, but it's
primarily about emergency *admissions*, bed occupancy and ambulance handover delays with a
sicker case mix - not about a spike in the raw number of people walking through A&E doors,
which if anything dips slightly in the depths of winter (January) rather than peaking then.

### Model comparison on the 12-month test window

![Test-period forecast vs. actual, by model](outputs/figures/ae_test_forecast_comparison.png)

![Model error comparison](outputs/figures/ae_model_error_comparison.png)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive | 59,800 | 66,300 | 2.56% |
| Holt-Winters | 61,100 | 73,700 | 2.59% |
| **SARIMA** | **29,800** | **36,100** | **1.29%** |
| Gradient boosting | 58,200 | 65,300 | 2.48% |

*(MAE/RMSE: typical forecast error in raw attendance counts - RMSE weights large misses
more heavily than MAE. MAPE: the same error as a percentage, which is easier to judge
against operational targets that are themselves expressed as percentages.)*

SARIMA is a clear winner, at roughly half the error of every other model. This isn't
because SARIMA is inherently a stronger model architecture than gradient boosting for
this kind of data - with under 200 monthly observations, none of these models had much
data to learn from, and the gap is plausibly explained by the COVID adjustment more than
anything else: SARIMA was the only model given a mechanism to treat 2020–21 as a one-off
shock rather than folding it into its learned seasonal pattern. Both baselines, and the
gradient boosting model, had no such mechanism and paid for it in every test-window
month, consistently forecasting a touch off the true trajectory rather than in one
specific direction.

### 12-month-ahead forecast

![12-month-ahead forecast](outputs/figures/ae_forecast_next_12_months.png)

| Month | Forecast | 95% interval |
|---|---|---|
| Jun 2026 | 2,377,700 | 2,152,000 – 2,603,400 |
| Jul 2026 | 2,413,700 | 2,105,700 – 2,721,700 |
| Aug 2026 | 2,265,200 | 1,915,100 – 2,615,300 |
| Sep 2026 | 2,314,400 | 1,944,100 – 2,684,600 |
| Oct 2026 | 2,430,600 | 2,049,700 – 2,811,600 |
| Nov 2026 | 2,380,200 | 1,990,900 – 2,769,600 |
| Dec 2026 | 2,391,000 | 1,991,500 – 2,790,500 |
| Jan 2027 | 2,321,300 | 1,907,500 – 2,735,100 |
| Feb 2027 | 2,172,000 | 1,739,500 – 2,604,500 |
| Mar 2027 | 2,469,200 | 2,015,500 – 2,922,800 |
| Apr 2027 | 2,375,200 | 1,900,700 – 2,849,600 |
| May 2027 | 2,489,500 | 1,996,400 – 2,982,700 |

The forecast (refit on the full 190-month history, SARIMA selected as the best model
above) continues the trend and seasonal pattern already visible in recent years, with
February 2027 the lowest month and March/May the highest, consistent with the
day-of-month-adjusted seasonality discussed above. The interval widens for months further
from the last observed data point - SARIMA compounds its own uncertainty forward, so a
forecast for next spring is honestly less certain than one for next month - reaching
roughly ±20% of the point forecast by May 2027 versus roughly ±9.5% for June 2026.

## Discussion

At under 200 monthly data points, none of the four models had a large amount of history
to learn from, which is part of why the simplest baseline (seasonal naive) wasn't far
behind two of the three more sophisticated approaches - a useful reminder that model
sophistication doesn't automatically buy accuracy on a small, noisy series. What did buy
a clear improvement here was a comparatively simple, targeted structural choice: telling
SARIMA explicitly which months were disrupted by COVID, rather than asking any model to
infer that from the data alone. That's arguably the main practical lesson of this
project - for operational forecasting on real-world series with known one-off shocks
(a pandemic, a strike, a major system outage), encoding that domain knowledge directly
into the model is likely to matter more than which forecasting algorithm is used.

## Limitations

- **National aggregate only.** This forecasts one England-wide total. A real staffing
  decision is made at trust or department level, where seasonal patterns, local
  population changes, and one-off local disruptions (e.g. a nearby hospital closure
  diverting patients) can differ substantially from the national picture.
- **Single train/test split.** Model comparison rests on one 12-month holdout rather than
  rolling-origin cross-validation across several holdout windows, so the reported MAPE
  gap between SARIMA and the other models, while large, is based on one test period
  rather than an average over several.
- **COVID flag is a judgement call.** The March 2020 – February 2021 window was chosen by
  inspecting the plotted series, not by a statistical changepoint detection method - a
  reasonable start given how visually unambiguous the disruption is, but not a rigorously
  validated boundary.
- **Gradient boosting hyperparameters were fixed, not tuned**, for the reasons noted in
  [CODE.md](CODE.md) - there wasn't enough data left over for a proper tuning split
  without further shrinking an already-small training set.
- **No exogenous demand drivers** (e.g. flu surveillance data, temperature, bank
  holidays) were used beyond calendar month and a COVID flag - these are plausible
  sources of forecast improvement noted below.

## Future Work

- **Rolling-origin backtesting.** Re-run the train/test split at several points through
  the series (e.g. every 6 months) rather than once at the end, to check whether SARIMA's
  advantage holds consistently or was partly a feature of this particular test window.
- **Sub-national forecasts.** Extend the same pipeline to individual NHS trusts or
  regions, where the actual staffing decisions this project is motivated by are made.
  NHS England publishes A&E data at trust level in the same statistical release used here.
- **Automated changepoint detection** for structural breaks (COVID being the obvious
  one so far, but not necessarily the last), instead of a manually-inspected date range,
  would make the pipeline more robust to re-running against future data with its own
  unforeseen disruptions.
- **Additional exogenous features**, most plausibly public holiday flags (bank holidays
  are known to shift A&E demand patterns) and basic weather/flu-season indicators, which
  are the kind of signals classical operational forecasting in this sector typically uses
  alongside calendar seasonality.
