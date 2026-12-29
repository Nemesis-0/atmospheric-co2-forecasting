# Atmospheric CO₂ Forecasting and Uncertainty

**How accurately can seasonal models forecast monthly CO₂ two years ahead, and how often do their prediction intervals cover the observations?**

Seasonal ARIMA had the lowest root mean squared error (RMSE) across 23 rolling forecast origins for NOAA’s monthly Mauna Loa CO₂ series. Its 80% prediction intervals covered 86.4% of observations in rolling validation and 11 of 24 months in the 2024–25 holdout. The model underpredicted CO₂ in 23 of those 24 months.

![Monthly signed errors for the December 2023 and December 2025 forecast origins](figures/forecast_updates.svg)

### How unusual was the holdout?

Pooling all 552 monthly forecasts gave an RMSE of 0.603 ppm, compared with 0.975 ppm for the single December 2023 forecast. Adjacent validation windows overlap by 12 months. The December 2001 forecast also covered only 11 months out of 24 at the 80% level. [Compare forecast errors and growth benchmarks](#a-seasonal-benchmark-with-growth).

After refitting through December 2025, the same specification overpredicted CO₂ in 10 of the next 11 months. Across [three matched January–November windows](#comparing-the-same-eleven-months), its 80% interval covered 5, 11 and 8 months out of 11.

### Reproduce the comparison

The two files are included. Install the [dependencies](requirements.txt), then run these commands from the repository root.

```bash
python3 -B notebooks/extension_2026.py
python3 -B notebooks/origin_checks.py --ets
```

The first command compares forecasts made from the same month of the year. The second reconstructs the original splits, fits seasonal benchmarks and tests the optimizer used for exponential smoothing. The archived ETS result differs from the [refit](#sensitivity-to-ets-estimation). Both keep the same SARIMA model ahead on rolling RMSE.

<details>
<summary>Data, development window, model specifications and validation design</summary>

## Data

**Source:** [NOAA Global Monitoring Laboratory — Trends in Atmospheric Carbon Dioxide](https://gml.noaa.gov/ccgg/trends/)  
**Series:** Mauna Loa monthly mean atmospheric CO₂  
**Local source file:** `data/raw/co2_mm_mlo.csv`  
**Forecasting target:** published monthly mean CO₂ concentration (`average`), measured in ppm

The July 2026 NOAA snapshot covers March 1958 through June 2026. The original model comparison and holdout evaluation end in December 2025. A [separate extract](data/mlo_2026_12_16.csv) supplies 11 observations for the [retrospective update](#a-second-forecast-origin).

The forecasting analysis uses the fixed window:

- **Analysis period:** January 1976 – December 2025
- **Development period:** January 1976 – December 2023
- **Final holdout:** January 2024 – December 2025
- **Development observations:** 576 months
- **Final holdout observations:** 24 months

The published `deseasonalized` series is not used as either the forecasting target or a predictor. Seasonal structure is instead modeled directly.

No backward filling, forward filling, or project-generated interpolation is applied to the forecasting target. Any interpolation already incorporated into the published NOAA Trends record is treated as part of the source data rather than reconstructed within this project.

![Monthly atmospheric CO2 development series](figures/co2_series_overview.png)

## Data and Structural Audit

The raw record is audited before any forecasting model is fit.

The audit examines:

- temporal coverage and monthly calendar continuity;
- missing and nonstandard measurement metadata;
- historical Scripps and NOAA measurement provenance;
- the temporary measurement-site transition following the 2022 Mauna Loa eruption;
- selection of the forecasting target and analysis window;
- trend and seasonal structure;
- candidate differencing specifications;
- ACF, PACF, and ADF diagnostics.

The development series shows a pronounced nonlinear upward trend and a stable annual seasonal pattern.

Mean annual peak-to-trough seasonal amplitude is approximately:

- **5.82 ppm** during 1976–1985;
- **6.00 ppm** during 2014–2023.

The correlation between annual CO₂ level and annual seasonal amplitude is only approximately **0.047**.

Because the absolute seasonal amplitude remains relatively stable while the overall series level rises substantially, additive seasonality is treated as the primary ETS seasonal representation.

For SARIMA modeling, structural diagnostics support

$$
d=1,\qquad D=1,\qquad s=12.
$$

The combined first and seasonal difference removes the major low-frequency and repeated annual dependence. ACF and PACF diagnostics motivate the parsimonious

$$
\mathrm{SARIMA}(0,1,1)(0,1,1)_{12}
$$

as the primary candidate before rolling-validation results are examined.

## Forecasting Design

### Final Holdout

The final evaluation period is fixed in advance as:

```text
2024-01 through 2025-12
```

The 2024–25 holdout played no role in preprocessing, model specification or model selection. The growth benchmarks were added after selection for a retrospective comparison.

### Rolling-Origin Validation

Model selection uses **expanding-window rolling-origin validation** on the development period.

The design uses:

- **forecast horizon:** 24 months;
- **origin spacing:** 12 months;
- **first origin:** December 1999;
- **last origin:** December 2021;
- **number of folds:** 23;
- **forecast-origin–horizon pairs per model:** 552.

The first fold trains on January 1976 through December 1999 and forecasts January 2000 through December 2001.

The final fold trains on January 1976 through December 2021 and forecasts January 2022 through December 2023.

Adjacent folds contain overlapping target months because the forecast horizon is 24 months while origins advance by 12 months. These observations represent different forecasting tasks at different lead times, so evaluation is defined over **forecast-origin–horizon pairs** rather than unique target months.

All candidate models use exactly the same folds.

## Candidate Models

Three simple baselines are evaluated first:

- **Naïve:** repeats the latest observed level;
- **Seasonal Naïve:** repeats the most recent 12-month seasonal cycle;
- **Drift:** extrapolates the average historical monthly change.

The trend and seasonal patterns in the development data motivated two exponential smoothing models and three seasonal ARIMA specifications. Model selection used rolling forecast errors, interval performance and model complexity.

### ETS

- `ETS(A,A,A)`
- `ETS(A,Ad,A)`

The second specification uses a damped additive trend.

### SARIMA

Primary candidate:

$$
\mathrm{SARIMA}(0,1,1)(0,1,1)_{12}.
$$

Two additional specifications test sensitivity to autoregressive terms.

$$
\mathrm{SARIMA}(1,1,1)(0,1,1)_{12}
$$

and

$$
\mathrm{SARIMA}(0,1,1)(1,1,1)_{12}.
$$

</details>

## Rolling-Validation Results

The tables below record the saved notebook outputs. In particular, the ETS(A,A,A) row, fold wins, horizon comparisons and interval summaries describe the original fit. Rerunning the default optimizer can change those numbers.

Point forecasts are evaluated using:

- **MAE**
- **RMSE**
- **seasonal MASE**

The MASE denominator is computed separately within each rolling-origin training fold using one-step seasonal-naïve errors, preventing future observations from entering the scaling calculation.

The primary SARIMA specification had the lowest overall error on all three metrics.

| Model | MAE | RMSE | MASE |
|---|---:|---:|---:|
| **SARIMA(0,1,1)(0,1,1)[12]** | **0.465** | **0.603** | **0.273** |
| SARIMA(1,1,1)(0,1,1)[12] | 0.469 | 0.609 | 0.275 |
| SARIMA(0,1,1)(1,1,1)[12] | 0.471 | 0.613 | 0.276 |
| ETS(A,A,A) | 0.503 | 0.650 | 0.295 |
| ETS(A,Ad,A) | 0.751 | 0.975 | 0.438 |
| Drift | 2.135 | 2.522 | 1.248 |
| Seasonal Naïve | 3.290 | 3.544 | 1.916 |
| Naïve | 3.221 | 3.781 | 1.879 |

Importantly, adding either the nonseasonal or seasonal AR extension does not improve validation performance. The most parsimonious SARIMA candidate therefore remains preferred.

Drift was the strongest simple benchmark in the original comparison (2.522 ppm). A closer benchmark repeats last year's monthly pattern and adds the annual growth in the training sample. With a five-year growth window the RMSE gap is **0.718 to 0.603 ppm**, about 16%.

### A seasonal benchmark with growth

For a window of $k$ years, subtract the annual mean $k$ years earlier from the last complete annual mean and divide by $k$. Add that growth once to last year's monthly pattern for months 1–12, twice for months 13–24. Each origin uses only prior data. This benchmark was added after model selection. All three windows are shown.

| Method | Rolling RMSE (ppm) | 2024–25 RMSE (ppm) |
|---|---:|---:|
| One year | 0.956 | 1.174 |
| Five years | 0.718 | 1.283 |
| Ten years | 0.719 | 1.339 |
| Selected SARIMA | 0.603 | 0.975 |

An [independent calculation](notebooks/origin_checks.py) uses a Gaussian likelihood for the differenced series. Mean signed error (observed minus predicted) was positive at 18 of 23 December origins, averaging +0.296 ppm across validation forecasts. It rose to +0.897 ppm in the final period. Near-zero means in development residuals do not imply unbiased long-horizon forecasts.

![Signed error by horizon in validation and the final period](figures/origin_errors.svg)

Run `python3 -B notebooks/origin_checks.py` from the project root for the original rolling diagnostics. The six 2026 outcomes available in the July file are kept separate from the [later update](#a-second-forecast-origin).

### Sensitivity to ETS estimation

The original notebook reports 0.650 ppm for ETS(A,A,A). A separate fit profiles initial states by least squares, checks the innovation recursion and selects among four smoothing starts by training likelihood. Its pooled RMSE was 0.639 ppm. Doubling the starts gave the same result to three decimals.

Running `python3 -B notebooks/origin_checks.py --ets` with statsmodels 0.14.4 yielded the following results over 23 rolling origins. Each predicts the next 24 months.

| Method | Pooled RMSE (ppm) |
|---|---:|
| ETS, default start | 0.683425 |
| ETS, best training likelihood among four starts | 0.638543 |
| ETS, profiled initial states | 0.638544 |
| Selected SARIMA | 0.602962 |

All 92 statsmodels fits reported convergence. On the December 2017 fold, the default start reached a training log likelihood of −112.85 and an RMSE of 0.867 ppm. The best training fit reached −111.77 and 0.500 ppm. Convergence alone did not ensure the same solution. The rerun preserves the model ranking but does not establish why the archived default differs. No validation outcomes entered the choice of starting solution.

The four-start statsmodels run used Linux, Python 3.13.5, NumPy 2.2.2, pandas 2.2.3, SciPy 1.15.2 and statsmodels 0.14.4. A separate Linux rerun of the notebooks with Python 3.13.1 and the same four package versions as the archived run also gave 0.683 ppm for default ETS and 0.603 ppm for SARIMA. Matching these versions did not reproduce the archived 0.650 ppm. The separate profile calculation also gave 0.639 with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3.

### Performance Across Forecast Origins

Pooling the squared errors of 552 forecasts before taking the square root gives 0.603 ppm for the selected SARIMA model. Computing RMSE separately at each of the 23 origins and then averaging gives 0.553 ppm. The first calculation puts more weight on large errors. The same two calculations give 0.650 and 0.603 ppm for the archived ETS fit.

| Model | Mean Fold RMSE | Median Fold RMSE | RMSE Fold Wins |
|---|---:|---:|---:|
| **SARIMA(0,1,1)(0,1,1)[12]** | **0.553** | 0.487 | 7 |
| ETS(A,A,A) | 0.603 | 0.518 | **8** |

The archived ETS fit had the lowest RMSE at eight origins, compared with seven for the selected SARIMA. SARIMA had the lower average RMSE.

### Performance Across Forecast Horizons

The archived ETS fit had a small advantage in months 1–6. The selected SARIMA had lower RMSE in each of the next three six-month periods.

| Model | 1–6 RMSE | 7–12 RMSE | 13–18 RMSE | 19–24 RMSE |
|---|---:|---:|---:|---:|
| Drift | 2.974 | 1.521 | 3.501 | 1.426 |
| ETS(A,A,A) | **0.448** | 0.451 | 0.798 | 0.804 |
| **SARIMA(0,1,1)(0,1,1)[12]** | 0.453 | **0.433** | **0.740** | **0.716** |

![Rolling-origin RMSE comparison](figures/rolling_validation_comparison.png)

## Forecast Uncertainty

ETS and SARIMA forecasts include model-based **80% and 95% prediction intervals**.

Uncertainty is evaluated using both:

- empirical interval coverage;
- interval width.

This distinction is important because high coverage alone can be achieved with excessively wide intervals.

For the selected SARIMA across all rolling-validation forecasts:

- **80% nominal interval coverage:** approximately **86.4%**
- **95% nominal interval coverage:** approximately **97.3%**

The historical rolling-validation intervals are therefore somewhat conservative overall.

Coverage is also evaluated separately across forecast-horizon bands rather than only in aggregate.

For the selected SARIMA, 80% empirical coverage ranges from approximately **79.0% to 91.3%** across the four horizon bands, while 95% coverage ranges from approximately **92.0% to 100%**.

## Final Model Selection

The final procedure is locked as

$$
\mathrm{SARIMA}(0,1,1)(0,1,1)_{12}
$$

before the January 2024–December 2025 holdout is examined.

The selection is based jointly on:

- overall rolling-validation point accuracy;
- robustness across forecast origins;
- horizon-specific forecasting performance;
- interval calibration and sharpness;
- model parsimony.

## Residual Diagnostics

The selected SARIMA is fit to the complete January 1976–December 2023 development sample before final holdout evaluation.

State-space initialization observations are excluded from residual diagnostics using the fitted model's initialization burn-in.

The diagnostic burn-in is **13 months**, leaving **563 residual observations**.

After burn-in:

- residual mean: approximately **0.023 ppm**;
- residual standard deviation: approximately **0.320 ppm**;
- minimum residual: approximately **-1.118 ppm**;
- maximum residual: approximately **1.273 ppm**.

Calendar-month residual means remain close to zero. Residual standard deviations differ, from about 0.221 ppm in October to 0.452 in April. In a separate validation check, nominal 80% coverage was 93.5% in October and 73.9% in April. Seasonal dispersion merits investigation, but the in-sample spread alone cannot establish the cause of these differences.

Ljung–Box diagnostics are:

| Lag | p-value |
|---:|---:|
| 12 | 0.810 |
| 24 | 0.801 |
| 36 | 0.850 |
| 48 | 0.727 |

These diagnostics provide no evidence of substantial remaining residual autocorrelation at the tested seasonal and multi-seasonal lags.

## Final Holdout Evaluation

The selected SARIMA model was fitted to observations through December 2023 to generate a 24-month forecast for January 2024–December 2025.

Final holdout performance is:

| Metric | Final Holdout |
|---|---:|
| MAE | **0.920 ppm** |
| RMSE | **0.975 ppm** |
| Seasonal MASE | **0.485** |
| 80% interval coverage | **45.8%** |
| 95% interval coverage | **91.7%** |
| Mean 80% interval width | 1.796 ppm |
| Mean 95% interval width | 2.747 ppm |

The final-holdout point error is larger than the historical rolling-validation error, although the seasonal MASE remains below 1.

The uncertainty results are more revealing.

The nominal 80% interval covers only **11 of the 24 holdout months**, while the nominal 95% interval covers **22 of 24 months**. The narrower interval therefore exhibits substantial undercoverage during the final period.

In validation the pooled 80% coverage was 86.4%. The December 2001 origin also covered only 11 of 24 months. December 2014 produced an RMSE of 1.212 ppm, exceeding the final period's 0.975. Consecutive validation origins share 12 target months. Treat each trajectory as a dependent sequence. A change in atmospheric growth remains a possible explanation for underprediction, not an identified cause.

Because the holdout contains only 24 observations, these empirical coverage rates are interpreted cautiously.

Forecast errors are also strongly directional:

- **23 of 24 months** are underforecast;
- **1 of 24 months** is overforecast;
- mean signed error (`actual - forecast`) is approximately **+0.90 ppm**.

The 2024–2025 observations therefore remain persistently above the forecast path implied by the historical dynamics estimated through December 2023.

![Final 24-month holdout forecast](figures/final_holdout_forecast.png)

No model specification or parameter choice is changed after observing these results.

The difference between historical rolling-validation calibration and final-holdout behavior is retained as a substantive limitation rather than removed through test-driven retuning.

## A second forecast origin

The 2026 extension refits the same seasonal model on the original 600 months through December 2025. Forecasts for all 11 months come from that one fit. No 2026 observations enter it. The July data vintage already contained six of these outcomes, so this is a retrospective check.

The model overpredicted in 10 of the 11 months in the December extract. Its 80% interval covered eight of those 11 observations.

| Evaluation period | Outcome file | RMSE, ppm | Mean error, ppm | Inside 80% interval | Inside 95% interval |
|---|---|---:|---:|---:|---:|
| 2024–25 holdout | July 2026 | 0.975 | +0.897 | 11/24 | 22/24 |
| Jan–Jun 2026 | July 2026 | 0.482 | −0.430 | 5/6 | 6/6 |
| Jan–Jun 2026 | December 2026 | 0.484 | −0.431 | 5/6 | 6/6 |
| Jul–Nov 2026 only | December 2026 | 0.740 | −0.499 | 3/5 | 4/5 |
| Jan–Nov 2026 | December 2026 | 0.614 | −0.462 | 8/11 | 10/11 |

Error equals observed minus forecast. Rows overlap. Only the last five months extend the earlier observation window. November was the sole positive error in 2026. The change in sign spans different fitting windows and horizons. It does not identify a permanent trend change.

The [NOAA Global Monitoring Laboratory, Mauna Loa monthly means](https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt) file dated December 16, 2026 supplies the monthly averages in ppm. June was revised from 431.44 to 431.43. Recent observations can be revised again. The [11 monthly values](data/mlo_2026_12_16.csv) and the original series are checked separately by `python3 -B notebooks/extension_2026.py`. The program prints the monthly forecasts, errors and interval counts without downloading or replacing data.

### Comparing the same eleven months

The original holdout covered two years, while the extension ended in November. To align seasons and forecast horizons, the comparison scores only months 1–11 after each December forecast origin. Each fit uses the selected SARIMA specification and observations from January 1976 through that December.

With the horizon held fixed, mean error was positive in 2024 and negative in both 2025 and 2026.

| Forecast origin | Target months | Mean error (ppm) | RMSE (ppm) | Overpredictions | Inside 80% interval |
|---|---|---:|---:|---:|---:|
| Dec 2023 | Jan–Nov 2024 | +0.674 | 0.801 | 1/11 | 5/11 |
| Dec 2024 | Jan–Nov 2025 | −0.102 | 0.221 | 7/11 | 11/11 |
| Dec 2025 | Jan–Nov 2026 | −0.462 | 0.614 | 10/11 | 8/11 |

Error is observed minus forecast. The first two target windows use the July 2026 snapshot and the last uses the December extract. This retrospective check uses overlapping training samples and revised observations. It cannot identify a lasting change in the underlying process.

The [extension script](notebooks/extension_2026.py) prints the matched comparison alongside the original windows. The December 2024 refit belongs only to this diagnostic. It leaves the 24-month forecast made from December 2023 intact.

## Interpretation

The project produces three main statistical findings.

First, modeling both trend and annual dependence is essential for this series. ETS and SARIMA substantially outperform simple level, seasonal, and drift benchmarks.

Second, the parsimonious SARIMA specification identified from the structural audit performs at least as well as more complex neighboring SARIMA specifications and provides the strongest overall rolling-validation accuracy.

Third, strong historical forecast performance does not guarantee equally strong future uncertainty calibration. The final holdout retains useful point-forecast accuracy but exhibits persistent underforecasting and substantial undercoverage of the nominal 80% interval.

This contrast between historical validation and final evaluation is treated as part of the forecasting result rather than as a reason to retune the model.

## Limitations

### Univariate Forecasting

The final model uses only the historical monthly CO₂ series.

It does not include external predictors or mechanistic drivers of atmospheric CO₂. The project therefore evaluates statistical time-series forecasting rather than causal or physical climate modeling.

### Final-Holdout Size

The final holdout contains only 24 monthly observations.

Coverage estimates are therefore subject to substantial sampling variability.

### Recent Forecast Bias

The final holdout shows persistent positive forecast errors, with observed CO₂ exceeding the forecast in 23 of 24 months.

This indicates that the recent trajectory is not fully represented by the historical dynamics estimated through December 2023.

The model is intentionally not revised after observing this result.

### Measurement History

The NOAA Trends record incorporates historical measurement and processing changes.

Following the November 2022 Mauna Loa eruption, observations were temporarily obtained from the Maunakea Observatories before Mauna Loa observations resumed in July 2023.

The published record is retained as provided and this measurement transition is documented rather than adjusted away.

### Source-Data Revision

NOAA Trends values may receive small revisions following additional quality-control processing.

The analysis is therefore tied to the local `co2_mm_mlo.csv` snapshot used in this repository.

### Scope

The project does not attempt to estimate causal climate effects, attribute changes to specific emissions sources, or make climate-policy claims.

Its scope is statistical forecasting methodology, temporal dependence, validation design, and predictive uncertainty.

<details>
<summary>Files, notebook order and original environment</summary>

## Repository Structure

```text
.
├── data/
│   ├── mlo_2026_12_16.csv
│   └── raw/
│       └── co2_mm_mlo.csv
├── figures/
│   ├── co2_series_overview.png
│   ├── final_holdout_forecast.png
│   ├── rolling_validation_comparison.png
│   ├── origin_errors.svg
│   └── forecast_updates.svg
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_model_validation.ipynb
│   ├── 03_final_forecast.ipynb
│   ├── origin_checks.py
│   └── extension_2026.py
├── .gitignore
├── README.md
└── requirements.txt
```

### `01_data_audit.ipynb`

Audits the NOAA source record and fixes the forecasting setup before model fitting.

The notebook covers:

- source metadata and measurement provenance;
- calendar continuity and measurement flags;
- target and analysis-window selection;
- development/final-holdout split;
- trend and seasonal structure;
- seasonal-amplitude analysis;
- robust STL decomposition;
- differencing assessment;
- ACF, PACF, and ADF diagnostics;
- justification of the initial SARIMA candidate structure.

No forecasting model is fit in this notebook.

### `02_model_validation.ipynb`

Implements the complete model-development and validation procedure.

The notebook includes:

- 23-fold expanding-window rolling-origin validation;
- Naïve, Seasonal Naïve, and Drift baselines;
- ETS candidates;
- structurally motivated SARIMA candidates;
- MAE, RMSE, and seasonal MASE;
- 80% and 95% prediction intervals;
- fold-level robustness analysis;
- horizon-specific point accuracy;
- horizon-specific interval calibration;
- final model selection;
- state-space residual diagnostics;
- Ljung–Box serial-correlation tests.

The 2024–2025 holdout is not used for model selection.

### `03_final_forecast.ipynb`

Fits the locked SARIMA procedure through December 2023 and evaluates it once against the untouched January 2024–December 2025 final holdout.

The notebook reports:

- final point-forecast metrics;
- empirical interval coverage;
- interval width;
- year-level performance;
- signed forecast bias;
- the final forecast visualization.

No post-holdout model retuning is performed.

## Reproducibility

The archived NOAA series is included at

```text
data/raw/co2_mm_mlo.csv
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

For the complete analysis narrative, run the notebooks in order:

```text
01_data_audit.ipynb
        ↓
02_model_validation.ipynb
        ↓
03_final_forecast.ipynb
```

Each notebook reconstructs the required analysis data directly from the raw source file rather than relying on hidden notebook state or pre-generated processed datasets.

The notebooks regenerate the original PNG figures in `figures/`. The two SVG figures summarize the separate follow-up analyses.

The reported results were produced using:

```text
Python       3.13.1
NumPy        2.2.2
pandas       2.2.3
SciPy        1.15.2
statsmodels  0.14.4
```

Required packages are listed in `requirements.txt`.

</details>
