# Model Specification: Cloud-Aware Gated Extra Trees (`extra_trees_model.py`)

> **Audience:** Developers and AI agents continuing work on this repository.  
> **Implementation:** [`extra_trees_model.py`](extra_trees_model.py)  
> **Project Context:** [`project.md`](project.md)

---

## 1. Purpose & High-Level Architecture

[`extra_trees_model.py`](extra_trees_model.py) implements and benchmarks **next-month ($t \rightarrow t+1$) oil palm yield forecasting** across **9 districts in Johor**, comparing:
1. **Naive Persistence** ($\hat{y}_{t+1} = y_t$)
2. **Khan et al. (2025) Weather-Only Baselines** (Linear Regression, Random Forest, Gradient Boosting, Extra Trees)
3. **Non-Gated Combined Extra Trees** (all weather, yield, and imputed satellite features concatenated)
4. **`CloudAwareGatedExtraTrees`** (two specialized `ExtraTreesRegressor` experts combined by a `pixel_reliability` gate + locally adaptive 90% Conformal Prediction intervals)

### Mathematical Formulation (`CloudAwareGatedExtraTrees`)
For each district-month observation at time $t$ with normalized satellite clear-pixel reliability $r_t \in [0, 1]$:

$$\hat{y}_{t+1} = g(r_t)\,\hat{y}_{\text{sat}, t} + \big(1 - g(r_t)\big)\,\hat{y}_{\text{wx}, t}$$

where:
- $\hat{y}_{\text{wx}, t} = E_{\text{weather}}(x^{\text{wx}}_t)$ is an `ExtraTreesRegressor` (`n_estimators=500`, `min_samples_leaf=2`, `max_features="sqrt"`).
- $\hat{y}_{\text{sat}, t} = E_{\text{satellite}}(x^{\text{sat}}_t)$ is an `ExtraTreesRegressor` (`n_estimators=500`, `min_samples_leaf=2`, `max_features="sqrt"`) trained only on clear rows (`pixel_reliability > 0` and non-null `ndvi_median_z`) with `sample_weight=pixel_reliability`.
- $g(r_t) = \min\big(w_{\max},\; \alpha \cdot r_t^{\gamma}\big)$ with $g(0) = 0$ and $w_{\max} = 0.65$ (if satellite is unavailable or `pixel_reliability <= 0`, $g = 0$ and the prediction falls back 100% to $E_{\text{weather}}$).
- **90% Conformal Prediction Interval:** Using individual tree predictions across `estimators_` in both experts:
  $$\sigma_{\text{comb}, t} = \sqrt{\big((1 - g_t)\,\sigma_{\text{wx}, t}\big)^2 + \big(g_t\,\sigma_{\text{sat}, t}\big)^2} + 10^{-4}$$
  $$\text{Interval}_{90\%} = \hat{y}_{t+1} \pm q_{0.90}\,\sigma_{\text{comb}, t}$$

---

## 2. What It Needs (Input Data & Feature Schema)

### Required Input File
- **Path:** [`dataset.csv`](dataset.csv)
- **Observed Shape:** `603` rows × `27` columns (`9` Johor districts × `67` monthly timestamps from `2021-02-01` to `2026-08-01`).
- **Districts (`9`):** `Batu Pahat`, `Kluang`, `Kota Tinggi`, `Kulai`, `Mersing`, `Muar`, `Pontian`, `Segamat`, `Tangkak`.
- **Target Column:** `target_next_month_yield` (verified identical to per-district `ffb_yield` shifted by `-1` month, `max diff = 0.0`).

### Column Handling Rules

| Category | Columns | How Used |
| :--- | :--- | :--- |
| **Target** | `target_next_month_yield` | Ground truth $y_{t+1}$ (t/ha) |
| **Ignored Overlapping Google Columns** | `valid_palm_pixels`, `satellite_available` | **Dropped immediately** in `build_feature_table()`. `valid_palm_pixels` is unnormalized raw pixel count across differently sized districts and linearly redundant with `pixel_reliability`; `satellite_available` is binary (`valid_palm_pixels > 0`). |
| **Non-Feature Keys** | `state`, `date`, `target_date`, `year` | Used for sorting/splitting only (not passed as model features so tree models do not rely on raw `year` for future extrapolation). |
| **Regime Metadata** | `s2_regime` (`pre_2022`, `post_2022`) | Used by `harmonize_satellite_regimes()` to z-score Sentinel-2 indices within each regime using **train-only (`<= 2024`)** mean/std. |
| **Gate Input** | `pixel_reliability` (`0.0–1.0`) | Drives $g(r_t)$ and sample weights for $E_{\text{satellite}}$. |

### Engineered Features (Strictly Causal, Per-District)
1. **Cyclical Seasonality:** `month_sin`, `month_cos`
2. **Yield Lags:** `ffb_yield` ($y_t$), `yield_lag1` ($y_{t-1}$), `yield_lag2` ($y_{t-2}$), `yield_lag3` ($y_{t-3}$), `yield_rolling3` (mean of $y_t, y_{t-1}, y_{t-2}$; early-row edges backfilled strictly with earlier known yield)
3. **Regime-Harmonized Satellite Indices:** `ndvi_median_z`, `ndre_median_z`, `gci_median_z` + 1-month lags `ndvi_median_z_lag1`, `ndre_median_z_lag1`, `gci_median_z_lag1`
4. **District Encoding:** `9` one-hot columns (`dist_Batu Pahat`, ..., `dist_Tangkak`)

### Exact Feature Matrix Per Model

| Model / Component | # Features | Exact Feature List |
| :--- | :---: | :--- |
| **Khan (2025) Weather-Only Baselines** | `23` | `RAW_WEATHER_COLS` (12: `rainfall_mm`, `temp_mean`, `temp_max`, `humidity`, `solar_radiation`, `rainfall_lag1`, `rainfall_lag3`, `rainfall_rolling3`, `rainfall_rolling6`, `temp_rolling3`, `solar_rolling3`, `humidity_rolling3`) + `month_sin`, `month_cos` + 9 `dist_*` |
| **Weather Expert ($E_{\text{weather}}$)** | `28` | Khan 23 features + `ffb_yield`, `yield_lag1`, `yield_lag2`, `yield_lag3`, `yield_rolling3` |
| **Satellite Expert ($E_{\text{satellite}}$)** | `18` | `ffb_yield` + `ndvi_median_z`, `ndre_median_z`, `gci_median_z` + `_lag1` (3) + `month_sin`, `month_cos` + 9 `dist_*` |
| **Non-Gated Combined Extra Trees** | `32` | Weather Expert 28 features + `ndvi_median_z`, `ndre_median_z`, `gci_median_z`, `pixel_reliability` (median-imputed when cloudy) |
| **Cloud-Aware Gate** | `1` | `pixel_reliability` |

### Missing Inputs for Full Project Roadmap ([`project.md`](project.md))
Not yet present in [`dataset.csv`](dataset.csv) and therefore **not yet wired into [`extra_trees_model.py`](extra_trees_model.py)**:
- **NOAA ONI CSV** (with 0–23 month ENSO lags)
- **Multi-horizon targets** ($t+3, t+6, t+12$ months ahead)
- Any updated Google Earth Engine export from teammate

---

## 3. Data Splitting & Calibration Protocol (Zero Test Leakage)

- **Train Split:** `year <= 2024` (`423` rows: `2021–2024`)
- **Test Split:** `year >= 2025` (`180` rows: `2025–2026`, completely unseen during training, regime normalization, gate fitting, and conformal calibration)
- **Internal OOF Calibration (`2023–2024` expanding folds within train):**
  - Fold 1: train `< 2023`, validate `2023`
  - Fold 2: train `< 2024`, validate `2024`
  - Produces `216` OOF predictions used to optimize $(\alpha, \gamma)$ via `L-BFGS-B` and compute conformal quantile `conformal_q90`.
  - Final experts are then refitted on all `423` rows of `2021–2024`.

---

## 4. What It Outputs

Running `python extra_trees_model.py` writes four artifacts under `outputs/`:

| Output File | Description | Key Columns / Fields |
| :--- | :--- | :--- |
| [`outputs/metrics_summary.csv`](outputs/metrics_summary.csv) | 2025–2026 test metrics across all 9 evaluated models | `Model`, `MAE`, `RMSE`, `R2` |
| [`outputs/fake_cloud_stress_test.csv`](outputs/fake_cloud_stress_test.csv) | Robustness comparison under 0%, 20%, 50%, 80% random satellite masking | `masked_pct`, `non_gated_MAE`, `non_gated_RMSE`, `non_gated_R2`, `gated_MAE`, `gated_RMSE`, `gated_R2`, `mean_gate_weight` |
| [`outputs/predictions_2025_2026.csv`](outputs/predictions_2025_2026.csv) | Row-level 2025–2026 predictions, expert outputs, gate weights, and 90% intervals | `district`, `date`, `target_date`, `year`, `month`, `ffb_yield`, `target_next_month_yield`, `pixel_reliability`, `pred_weather_expert`, `pred_satellite_expert`, `gate_weight`, `pred_gated`, `pred_lower_90`, `pred_upper_90`, `interval_width_90`, `abs_error` |
| [`outputs/calibration_info.json`](outputs/calibration_info.json) | OOF calibration diagnostics & fitted parameters | `oof_samples`, `oof_weather_only_rmse`, `oof_satellite_only_rmse`, `oof_gated_rmse`, `gate_alpha`, `gate_gamma`, `conformal_q90` |

### Observed Benchmark Results (`2025–2026` Test Set)

| Model | MAE (t/ha) | RMSE (t/ha) | $R^2$ |
| :--- | :---: | :---: | :---: |
| Naive Persistence ($y_t$) | `0.1625` | `0.2061` | `0.6337` |
| Khan (2025) Linear Regression [Weather] | `0.1803` | `0.2268` | `0.5565` |
| Khan (2025) Random Forest [Weather] | `0.2196` | `0.2737` | `0.3537` |
| Khan (2025) Gradient Boosting [Weather] | `0.2237` | `0.2790` | `0.3285` |
| Khan (2025) Extra Trees [Weather] | `0.1873` | `0.2293` | `0.5465` |
| Non-Gated Combined Extra Trees | `0.1440` | `0.1819` | `0.7147` |
| Satellite Expert Only (Extra Trees) | `0.1483` | `0.1890` | `0.6919` |
| Weather+Yield Expert Only (Extra Trees) | `0.1421` | `0.1792` | `0.7232` |
| **Cloud-Aware Gated Extra Trees (Ours)** | **`0.1421`** | **`0.1792`** | **`0.7232`** |

- **90% Conformal Interval Calibration:** `conformal_q90 = 1.9658` → **`92.8%` empirical coverage** on `2025–2026` (`mean interval width = 0.6906 t/ha`).
- **Fake-Cloud Stress Test (`2025–2026`):**
  - `Non-Gated Combined Extra Trees`: `R² = 0.7147` (0% masked) → `0.7135` (20%) → `0.7120` (50%) → `0.7073` (80%).
  - `Cloud-Aware Gated Extra Trees`: held constant at `R² = 0.7232`, `MAE = 0.1421`.

---

## 5. Honest Findings & Known Limitations

Agents and reviewers should be aware of four concrete empirical findings from running the pipeline on [`dataset.csv`](dataset.csv):

1. **The OOF-Calibrated Gate Learned `gate_alpha = 0.0000` (`gate_weight = 0.0`):**
   - On the `2023–2024` OOF calibration folds (`216` rows), `Weather+Yield Expert` achieved `RMSE = 0.1785`, whereas `Satellite Expert` achieved `RMSE = 0.1993` (and `0.1888` even when given all yield lags in a diagnostic check).
   - Because `Weather+Yield` consistently outperformed `Satellite` on `2023–2024` OOF, the unconstrained MSE-minimizing optimizer set `gate_alpha = 0.0`, causing `CloudAwareGatedExtraTrees` to fall back 100% to `Weather+Yield Expert` on `2025–2026`.
   - **Why:** In [`dataset.csv`](dataset.csv), `ffb_yield` has a strong 1-month linear correlation with `target_next_month_yield` (`r = 0.854` in `post_2022`, `0.760` in `pre_2022`), whereas `ndvi_median` (`r = 0.095` in `post_2022`, `-0.022` in `pre_2022`) has weak immediate 1-month correlation.
   - *Note:* In an exploratory diagnostic on `2025–2026` where `Satellite Expert` received `ffb_yield` and a fixed heuristic gate $g = g_{\max} \cdot r$ ($g_{\max} \in [0.2, 0.4]$) was applied, blended $R^2$ reached `0.7251` (`RMSE = 0.1785`)—showing satellite can add slight signal on clear months, though OOF validation in `2023–2024` did not automatically select $g > 0$.

2. **Sharp Sentinel-2 Processing Baseline Shift (`s2_regime`):**
   - Between `2022-01-01` (`pre_2022`, 108 rows) and `2022-02-01` (`post_2022`, 495 rows), raw vegetation indices drop abruptly (e.g., `ndvi_median` mean shifts from `0.789` to `0.528`; `gci_median` from `5.049` to `1.870`).
   - Any downstream model consuming Sentinel-2 columns **must** keep the within-regime z-score harmonization (`harmonize_satellite_regimes()`) or wait for a harmonized Google Earth Engine export; otherwise trees treat the 2022 sensor offset as vegetation collapse.

3. **Weather-Only Models Underperform Persistence for 1-Month-Ahead Forecasting:**
   - Khan et al. (2025) weather-only Extra Trees achieves `R² = 0.5465` (`MAE = 0.1873`), behind Naive Persistence (`R² = 0.6337`, `MAE = 0.1625`), because month-to-month FFB yield has strong autocorrelation (`ffb_yield` is the #1 feature at `0.2331` importance). Adding `ffb_yield` and lagged yield pushes Extra Trees to `R² = 0.7232`.

4. **Multi-Horizon & El Niño (`ONI`) Scope Not Yet Active:**
   - Currently, [`extra_trees_model.py`](extra_trees_model.py) predicts **$t+1$ (1 month ahead)** only and does not include **NOAA ONI (0–23 month lags)** yet.

---

## 6. Recommended Next Steps for Agents

1. **Add NOAA ONI CSV & Multi-Horizon Targets ($h = 1, 3, 6, 12$):**
   - Precompute 0–23 month ONI lags *before* merging onto `2021–2026` dates so no training rows are dropped.
   - Train per-horizon `CloudAwareGatedExtraTrees` models and verify 2023–24 El Niño early warning on `2024–2026`.
2. **Make the Satellite Expert Predict Yield Residuals or Use Longer Lags:**
   - Test longer satellite lags (`lag2`, `lag3`, `lag6`) where canopy water stress precedes bunch yield loss, or train $E_{\text{satellite}}$ to predict the residual $(y_{t+h} - \hat{y}_{\text{wx}, t})$ on clear months (`pixel_reliability >= 0.5`) so the gate genuinely activates ($g > 0$) on clear skies and drops toward $0$ on cloudy Mersing months.
3. **Swap/Verify Friend's Google Earth Engine Export:**
   - When updated Sentinel-2 data arrives, check whether the `pre_2022`/`post_2022` offset is fixed at the source and confirm which clear-pixel column replaces `pixel_reliability`.
