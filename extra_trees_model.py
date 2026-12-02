"""Cloud-Aware Gated Extra Trees pipeline for Johor oil palm yield forecasting.

Implements:
1. Explicit feature-schema handling that ignores overlapping Google Earth Engine
   columns (`valid_palm_pixels`, `satellite_available`) and retains normalized
   `pixel_reliability` (0-1) plus `s2_regime`-harmonized vegetation indices.
2. Baselines from Khan et al. (2025): Linear Regression, Random Forest,
   Gradient Boosting, and Extra Trees (weather-only), plus Naive Persistence and
   a Non-Gated Combined Extra Trees baseline.
3. Cloud-Aware Gated Extra Trees:
   - Weather Expert (ExtraTreesRegressor): weather + lags + past yield + season + district
   - Satellite Expert (ExtraTreesRegressor): Sentinel-2 palm health (NDVI, NDRE, GCI) + season + district
   - Cloud-Aware Gate: monotonic function of `pixel_reliability` calibrated via
     expanding-window out-of-fold validation on 2021-2024 (zero test leakage).
4. Locally Adaptive Conformal Prediction (90% prediction intervals) using the
   Extra Trees ensemble spread (`estimators_`).
5. Fake-cloud stress test (20%, 50%, 80% satellite masking) and Mersing gate check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


DATA_PATH = Path("dataset.csv")
OUTPUT_DIR = Path("outputs")

# Overlapping Google Earth Engine columns intentionally ignored:
# - `valid_palm_pixels` is raw pixel count (linearly redundant with `pixel_reliability`
#   and unnormalized across districts of different plantation sizes).
# - `satellite_available` is binary indicator (1 iff `valid_palm_pixels > 0`).
IGNORED_OVERLAPPING_GOOGLE_COLS = ["valid_palm_pixels", "satellite_available"]
NON_FEATURE_COLS = ["state", "date", "target_date", "year"]
TARGET_COL = "target_next_month_yield"

RAW_WEATHER_COLS = [
    "rainfall_mm",
    "temp_mean",
    "temp_max",
    "humidity",
    "solar_radiation",
    "rainfall_lag1",
    "rainfall_lag3",
    "rainfall_rolling3",
    "rainfall_rolling6",
    "temp_rolling3",
    "solar_rolling3",
    "humidity_rolling3",
]

RAW_SATELLITE_INDICES = ["ndvi_median", "ndre_median", "gci_median"]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R^2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def build_feature_table(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Engineer causal per-district features without target leakage.

    Drops overlapping Google Earth Engine columns (`valid_palm_pixels`,
    `satellite_available`) while keeping `pixel_reliability` and `s2_regime`.
    """
    df = df_raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    # Drop overlapping Google columns explicitly
    cols_to_drop = [c for c in IGNORED_OVERLAPPING_GOOGLE_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Cyclical seasonality
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    # Causal past yield lags per district (known at time t)
    g = df.groupby("district", sort=False)
    df["yield_lag1"] = g["ffb_yield"].shift(1).fillna(df["ffb_yield"])
    df["yield_lag2"] = g["ffb_yield"].shift(2).fillna(df["yield_lag1"])
    df["yield_lag3"] = g["ffb_yield"].shift(3).fillna(df["yield_lag2"])
    df["yield_rolling3"] = (df["ffb_yield"] + df["yield_lag1"] + df["yield_lag2"]) / 3.0

    # District one-hot encoding
    district_dummies = pd.get_dummies(df["district"], prefix="dist", dtype=float)
    district_cols = list(district_dummies.columns)
    df = pd.concat([df, district_dummies], axis=1)

    return df, district_cols


def harmonize_satellite_regimes(
    train_df: pd.DataFrame, eval_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Z-score Sentinel-2 indices within `s2_regime` using train-only stats.

    Fixes the sharp Sentinel-2 baseline processing shift between `pre_2022`
    (<= 2022-01) and `post_2022` (>= 2022-02) without test-set leakage.
    """
    train_out = train_df.copy()
    eval_out = eval_df.copy()
    regime_stats: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for col in RAW_SATELLITE_INDICES:
        regime_stats[col] = {}
        z_col = f"{col}_z"
        train_out[z_col] = np.nan
        eval_out[z_col] = np.nan

        for regime, grp in train_out.groupby("s2_regime"):
            mu = float(grp[col].mean(skipna=True))
            sd = float(grp[col].std(skipna=True))
            if not np.isfinite(sd) or sd < 1e-8:
                sd = 1.0
            regime_stats[col][str(regime)] = (mu, sd)

            tr_mask = train_out["s2_regime"] == regime
            ev_mask = eval_out["s2_regime"] == regime
            train_out.loc[tr_mask, z_col] = (train_out.loc[tr_mask, col] - mu) / sd
            eval_out.loc[ev_mask, z_col] = (eval_out.loc[ev_mask, col] - mu) / sd

    return train_out, eval_out, regime_stats


def add_satellite_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add lagged regime-normalized satellite features per district."""
    out = df.sort_values(["district", "date"]).copy()
    g = out.groupby("district", sort=False)
    for col in ["ndvi_median_z", "ndre_median_z", "gci_median_z"]:
        out[f"{col}_lag1"] = g[col].shift(1)
    return out


class CloudAwareGatedExtraTrees:
    """Two-expert Extra Trees architecture with a cloud-aware gate and conformal intervals."""

    def __init__(
        self,
        weather_cols: List[str],
        satellite_cols: List[str],
        n_estimators: int = 500,
        random_state: int = 42,
    ) -> None:
        self.weather_cols = weather_cols
        self.satellite_cols = satellite_cols
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.weather_expert = ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
        self.satellite_imputer = SimpleImputer(strategy="median")
        self.satellite_expert = ExtraTreesRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_state + 1,
            n_jobs=-1,
        )

        # Gate parameters: g(r) = min(w_max, alpha * r^gamma), with g(0) = 0
        self.gate_alpha: float = 0.25
        self.gate_gamma: float = 1.0
        self.gate_w_max: float = 0.65

        # Conformal calibration quantile at 90% coverage
        self.conformal_q90: float = 1.645

    def _make_expert(self, seed_offset: int) -> ExtraTreesRegressor:
        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=self.random_state + seed_offset,
            n_jobs=-1,
        )

    def _fit_experts_on(
        self, df_tr: pd.DataFrame
    ) -> Tuple[ExtraTreesRegressor, SimpleImputer, ExtraTreesRegressor]:
        wx_model = self._make_expert(0)
        wx_model.fit(df_tr[self.weather_cols], df_tr[TARGET_COL])

        sat_mask = (df_tr["pixel_reliability"] > 0) & df_tr["ndvi_median_z"].notna()
        sat_df = df_tr.loc[sat_mask]
        sat_imp = SimpleImputer(strategy="median")
        X_sat = sat_imp.fit_transform(sat_df[self.satellite_cols])

        sat_model = self._make_expert(1)
        sat_model.fit(
            X_sat,
            sat_df[TARGET_COL],
            sample_weight=sat_df["pixel_reliability"].to_numpy(),
        )
        return wx_model, sat_imp, sat_model

    @staticmethod
    def _tree_mean_and_std(
        model: ExtraTreesRegressor, X: np.ndarray | pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        tree_preds = np.column_stack([est.predict(X_arr) for est in model.estimators_])
        return tree_preds.mean(axis=1), tree_preds.std(axis=1)

    def gate_weight(self, pixel_reliability: np.ndarray) -> np.ndarray:
        """Compute monotonic cloud-aware weight g(r) in [0, w_max], with g(0) = 0."""
        r = np.clip(np.asarray(pixel_reliability, dtype=float), 0.0, 1.0)
        raw = self.gate_alpha * np.power(r, self.gate_gamma)
        g = np.clip(raw, 0.0, self.gate_w_max)
        g = np.where(r <= 0.0, 0.0, g)
        return g

    def fit(self, train_df: pd.DataFrame) -> Dict[str, float]:
        """Fit experts on full training set and calibrate gate & conformal intervals via temporal OOF."""
        # Expanding temporal CV within 2021-2024 (use 2023-2024 as OOF validation folds
        # so both pre_2022 and post_2022 Sentinel-2 regimes are represented in training)
        oof_years = [y for y in sorted(train_df["year"].unique()) if y >= 2023]
        oof_y, oof_w, oof_s, oof_r, oof_w_std, oof_s_std = [], [], [], [], [], []

        for val_year in oof_years:
            tr_sub = train_df[train_df["year"] < val_year]
            va_sub = train_df[train_df["year"] == val_year]
            if len(tr_sub) < 50 or len(va_sub) == 0:
                continue

            wx_m, sat_imp, sat_m = self._fit_experts_on(tr_sub)
            w_mean, w_std = self._tree_mean_and_std(wx_m, va_sub[self.weather_cols])

            X_sat_va = sat_imp.transform(va_sub[self.satellite_cols])
            s_mean, s_std = self._tree_mean_and_std(sat_m, X_sat_va)

            # Force satellite unavailable rows to fall back cleanly
            avail = (va_sub["pixel_reliability"].to_numpy() > 0) & va_sub["ndvi_median_z"].notna().to_numpy()
            s_mean = np.where(avail, s_mean, w_mean)
            s_std = np.where(avail, s_std, w_std)

            oof_y.append(va_sub[TARGET_COL].to_numpy())
            oof_w.append(w_mean)
            oof_s.append(s_mean)
            oof_r.append(va_sub["pixel_reliability"].to_numpy())
            oof_w_std.append(w_std)
            oof_s_std.append(s_std)

        y_oof = np.concatenate(oof_y)
        w_oof = np.concatenate(oof_w)
        s_oof = np.concatenate(oof_s)
        r_oof = np.concatenate(oof_r)
        w_std_oof = np.concatenate(oof_w_std)
        s_std_oof = np.concatenate(oof_s_std)

        # Fit monotonic cloud-aware gate parameters on OOF predictions
        def gate_loss(params: np.ndarray) -> float:
            alpha, gamma = params
            g = np.clip(alpha * np.power(np.clip(r_oof, 0.0, 1.0), gamma), 0.0, self.gate_w_max)
            g = np.where(r_oof <= 0.0, 0.0, g)
            pred = g * s_oof + (1.0 - g) * w_oof
            return float(np.mean((y_oof - pred) ** 2))

        res = minimize(
            gate_loss,
            x0=np.array([0.30, 1.0]),
            bounds=[(0.0, 1.0), (0.5, 3.0)],
            method="L-BFGS-B",
        )
        self.gate_alpha, self.gate_gamma = float(res.x[0]), float(res.x[1])

        # Calibrate locally adaptive 90% conformal score on OOF residuals
        g_oof = self.gate_weight(r_oof)
        pred_oof = g_oof * s_oof + (1.0 - g_oof) * w_oof
        comb_std_oof = np.sqrt(((1.0 - g_oof) * w_std_oof) ** 2 + (g_oof * s_std_oof) ** 2) + 1e-4
        nonconformity = np.abs(y_oof - pred_oof) / comb_std_oof

        n = len(nonconformity)
        q_level = min(1.0, np.ceil((n + 1) * 0.90) / n)
        self.conformal_q90 = float(np.quantile(nonconformity, q_level))

        # Fit final experts on full 2021-2024 training data
        self.weather_expert, self.satellite_imputer, self.satellite_expert = self._fit_experts_on(
            train_df
        )

        return {
            "oof_samples": int(n),
            "oof_weather_only_rmse": float(np.sqrt(mean_squared_error(y_oof, w_oof))),
            "oof_satellite_only_rmse": float(np.sqrt(mean_squared_error(y_oof, s_oof))),
            "oof_gated_rmse": float(np.sqrt(mean_squared_error(y_oof, pred_oof))),
            "gate_alpha": self.gate_alpha,
            "gate_gamma": self.gate_gamma,
            "conformal_q90": self.conformal_q90,
        }

    def predict_detailed(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return expert predictions, gate weights, combined prediction, and 90% intervals."""
        w_mean, w_std = self._tree_mean_and_std(self.weather_expert, df[self.weather_cols])

        X_sat = self.satellite_imputer.transform(df[self.satellite_cols])
        s_mean, s_std = self._tree_mean_and_std(self.satellite_expert, X_sat)

        r = df["pixel_reliability"].to_numpy()
        avail = (r > 0.0) & df["ndvi_median_z"].notna().to_numpy()
        eff_r = np.where(avail, r, 0.0)

        g = self.gate_weight(eff_r)
        s_mean_eff = np.where(avail, s_mean, w_mean)
        s_std_eff = np.where(avail, s_std, w_std)

        y_pred = g * s_mean_eff + (1.0 - g) * w_mean
        comb_std = np.sqrt(((1.0 - g) * w_std) ** 2 + (g * s_std_eff) ** 2) + 1e-4
        half_width = self.conformal_q90 * comb_std

        return pd.DataFrame(
            {
                "pred_weather_expert": w_mean,
                "pred_satellite_expert": s_mean_eff,
                "gate_weight": g,
                "pred_gated": y_pred,
                "pred_lower_90": y_pred - half_width,
                "pred_upper_90": y_pred + half_width,
                "interval_width_90": 2.0 * half_width,
            },
            index=df.index,
        )


def run_fake_cloud_stress_test(
    test_df: pd.DataFrame,
    gated_model: CloudAwareGatedExtraTrees,
    non_gated_model: ExtraTreesRegressor,
    non_gated_imputer: SimpleImputer,
    non_gated_cols: List[str],
    mask_fractions: Tuple[float, ...] = (0.0, 0.20, 0.50, 0.80),
    seed: int = 42,
) -> pd.DataFrame:
    """Mask 20%, 50%, 80% of satellite observations at test time and compare robustness."""
    rng = np.random.default_rng(seed)
    rows = []
    y_true = test_df[TARGET_COL].to_numpy()

    for frac in mask_fractions:
        masked_df = test_df.copy()
        if frac > 0.0:
            drop_mask = rng.random(len(masked_df)) < frac
            for col in ["ndvi_median_z", "ndre_median_z", "gci_median_z"]:
                masked_df.loc[drop_mask, col] = np.nan
            masked_df.loc[drop_mask, "pixel_reliability"] = 0.0

        # Non-gated combined Extra Trees (treats masked months via median imputation)
        X_ng = non_gated_imputer.transform(masked_df[non_gated_cols])
        pred_ng = non_gated_model.predict(X_ng)
        m_ng = evaluate_predictions(y_true, pred_ng)

        # Cloud-aware gated Extra Trees (dynamically lowers gate_weight to 0 when cloudy)
        det_g = gated_model.predict_detailed(masked_df)
        m_g = evaluate_predictions(y_true, det_g["pred_gated"].to_numpy())

        rows.append(
            {
                "masked_pct": int(frac * 100),
                "non_gated_MAE": m_ng["MAE"],
                "non_gated_RMSE": m_ng["RMSE"],
                "non_gated_R2": m_ng["R2"],
                "gated_MAE": m_g["MAE"],
                "gated_RMSE": m_g["RMSE"],
                "gated_R2": m_g["R2"],
                "mean_gate_weight": float(det_g["gate_weight"].mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(DATA_PATH)
    df, district_cols = build_feature_table(df_raw)

    # Strict out-of-time split: Train 2021-2024, Test 2025-2026
    train_raw = df[df["year"] <= 2024].copy()
    test_raw = df[df["year"] >= 2025].copy()

    train_df, test_df, regime_stats = harmonize_satellite_regimes(train_raw, test_raw)
    combined = add_satellite_lags(pd.concat([train_df, test_df], axis=0))
    train_df = combined[combined["year"] <= 2024].sort_values(["district", "date"]).reset_index(drop=True)
    test_df = combined[combined["year"] >= 2025].sort_values(["district", "date"]).reset_index(drop=True)

    # Feature groups ("what the models take")
    khan_weather_cols = RAW_WEATHER_COLS + ["month_sin", "month_cos"] + district_cols
    weather_expert_cols = (
        RAW_WEATHER_COLS
        + ["ffb_yield", "yield_lag1", "yield_lag2", "yield_lag3", "yield_rolling3"]
        + ["month_sin", "month_cos"]
        + district_cols
    )
    satellite_expert_cols = [
        "ffb_yield",
        "ndvi_median_z",
        "ndre_median_z",
        "gci_median_z",
        "ndvi_median_z_lag1",
        "ndre_median_z_lag1",
        "gci_median_z_lag1",
        "month_sin",
        "month_cos",
    ] + district_cols
    non_gated_cols = weather_expert_cols + [
        "ndvi_median_z",
        "ndre_median_z",
        "gci_median_z",
        "pixel_reliability",
    ]

    print("=" * 72)
    print("INPUT SPECIFICATION (WHAT EXTRA TREES TAKES)")
    print("=" * 72)
    print(f"Dataset rows: {len(df)} | Train (2021-2024): {len(train_df)} | Test (2025-2026): {len(test_df)}")
    print(f"Ignored overlapping Google cols: {IGNORED_OVERLAPPING_GOOGLE_COLS}")
    print(f"Target: {TARGET_COL} (next-month FFB yield, t/ha)")
    print(f"Khan et al. (2025) weather-only features ({len(khan_weather_cols)}): {RAW_WEATHER_COLS} + month_sin/cos + 9 district dummies")
    print(f"Weather Expert features ({len(weather_expert_cols)}): Khan weather + ffb_yield & lags (lag1-3, roll3)")
    print(f"Satellite Expert features ({len(satellite_expert_cols)}): ffb_yield + regime-z NDVI/NDRE/GCI + lag1 + month_sin/cos + 9 district dummies")
    print("Cloud-Aware Gate input: pixel_reliability (0.0 to 1.0)")

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    results = []

    # 0. Naive Persistence
    pred_persist = test_df["ffb_yield"].to_numpy()
    results.append({"Model": "Naive Persistence (y_t)", **evaluate_predictions(y_test, pred_persist)})

    # 1. Khan et al. (2025) weather-only baselines
    khan_models = {
        "Khan (2025) Linear Regression [Weather]": Pipeline(
            [("scaler", MinMaxScaler()), ("model", LinearRegression())]
        ),
        "Khan (2025) Random Forest [Weather]": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Khan (2025) Gradient Boosting [Weather]": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
        ),
        "Khan (2025) Extra Trees [Weather]": ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }
    for name, mdl in khan_models.items():
        mdl.fit(train_df[khan_weather_cols], y_train)
        pred = mdl.predict(test_df[khan_weather_cols])
        results.append({"Model": name, **evaluate_predictions(y_test, pred)})

    # 2. Non-Gated Combined Extra Trees
    ng_imputer = SimpleImputer(strategy="median")
    X_tr_ng = ng_imputer.fit_transform(train_df[non_gated_cols])
    X_te_ng = ng_imputer.transform(test_df[non_gated_cols])
    ng_et = ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1
    )
    ng_et.fit(X_tr_ng, y_train)
    pred_ng = ng_et.predict(X_te_ng)
    results.append({"Model": "Non-Gated Combined Extra Trees", **evaluate_predictions(y_test, pred_ng)})

    # 3. Cloud-Aware Gated Extra Trees + Conformal Intervals
    gated_model = CloudAwareGatedExtraTrees(
        weather_cols=weather_expert_cols,
        satellite_cols=satellite_expert_cols,
        n_estimators=500,
        random_state=42,
    )
    calib_info = gated_model.fit(train_df)
    det_test = gated_model.predict_detailed(test_df)

    results.append(
        {
            "Model": "Weather+Yield Expert Only (Extra Trees)",
            **evaluate_predictions(y_test, det_test["pred_weather_expert"].to_numpy()),
        }
    )
    results.append(
        {
            "Model": "Satellite Expert Only (Extra Trees)",
            **evaluate_predictions(y_test, det_test["pred_satellite_expert"].to_numpy()),
        }
    )
    results.append(
        {
            "Model": "Cloud-Aware Gated Extra Trees (Ours)",
            **evaluate_predictions(y_test, det_test["pred_gated"].to_numpy()),
        }
    )

    metrics_df = pd.DataFrame(results)
    print("\n" + "=" * 72)
    print("2025-2026 OUT-OF-TIME TEST PERFORMANCE")
    print("=" * 72)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Uncertainty coverage
    covered = (
        (y_test >= det_test["pred_lower_90"].to_numpy())
        & (y_test <= det_test["pred_upper_90"].to_numpy())
    ).mean()
    mean_width = det_test["interval_width_90"].mean()
    print("\n" + "=" * 72)
    print("GATE CALIBRATION & 90% CONFORMAL UNCERTAINTY")
    print("=" * 72)
    print(f"Gate formula: g(r) = min({gated_model.gate_w_max:.2f}, {calib_info['gate_alpha']:.4f} * r^{calib_info['gate_gamma']:.4f}) [g(0)=0]")
    print(f"Conformal q90 scale: {calib_info['conformal_q90']:.4f}")
    print(f"2025-2026 Empirical 90% Coverage: {covered * 100:.1f}% | Mean Interval Width: {mean_width:.4f} t/ha")

    # Top feature importances from Weather Expert and Satellite Expert
    wx_imp = pd.Series(gated_model.weather_expert.feature_importances_, index=weather_expert_cols).sort_values(ascending=False)
    sat_imp = pd.Series(gated_model.satellite_expert.feature_importances_, index=satellite_expert_cols).sort_values(ascending=False)
    print("\nTop 8 Weather Expert Features:")
    print(wx_imp.head(8).to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nTop 6 Satellite Expert Features:")
    print(sat_imp.head(6).to_string(float_format=lambda x: f"{x:.4f}"))

    # Gate check by district (highlight Mersing)
    out_df = pd.concat(
        [
            test_df[["district", "date", "target_date", "year", "month", "ffb_yield", TARGET_COL, "pixel_reliability"]],
            det_test,
        ],
        axis=1,
    )
    out_df["abs_error"] = (out_df[TARGET_COL] - out_df["pred_gated"]).abs()
    district_summary = (
        out_df.groupby("district")
        .agg(
            mean_reliability=("pixel_reliability", "mean"),
            zero_sat_months=("pixel_reliability", lambda s: int((s == 0).sum())),
            mean_gate_weight=("gate_weight", "mean"),
            MAE=("abs_error", "mean"),
        )
        .sort_values("mean_reliability")
    )
    print("\n" + "=" * 72)
    print("PER-DISTRICT GATE & ERROR SUMMARY (2025-2026)")
    print("=" * 72)
    print(district_summary.to_string(float_format=lambda x: f"{x:.4f}"))

    # Fake-cloud stress test
    stress_df = run_fake_cloud_stress_test(
        test_df=test_df,
        gated_model=gated_model,
        non_gated_model=ng_et,
        non_gated_imputer=ng_imputer,
        non_gated_cols=non_gated_cols,
    )
    print("\n" + "=" * 72)
    print("FAKE-CLOUD STRESS TEST (20%, 50%, 80% MASKED SATELLITE)")
    print("=" * 72)
    print(stress_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Sample output rows
    print("\n" + "=" * 72)
    print("SAMPLE PREDICTIONS (FIRST 6 TEST ROWS)")
    print("=" * 72)
    sample_cols = [
        "district",
        "target_date",
        TARGET_COL,
        "pixel_reliability",
        "gate_weight",
        "pred_weather_expert",
        "pred_satellite_expert",
        "pred_gated",
        "pred_lower_90",
        "pred_upper_90",
    ]
    print(out_df[sample_cols].head(6).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Save outputs
    metrics_df.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)
    stress_df.to_csv(OUTPUT_DIR / "fake_cloud_stress_test.csv", index=False)
    out_df.to_csv(OUTPUT_DIR / "predictions_2025_2026.csv", index=False)
    with open(OUTPUT_DIR / "calibration_info.json", "w", encoding="utf-8") as f:
        json.dump(calib_info, f, indent=2)


if __name__ == "__main__":
    main()
