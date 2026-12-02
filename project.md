# AIT301 Final Project Plan: Cloud-Aware & El Niño Early-Warning Oil Palm Yield Prediction in Johor

> **Status:** Data preparation in progress (waiting on merged Sentinel-2 + NASA POWER + MPOB dataset, plus NOAA ONI CSV). This document captures the coursework requirements, unified research design, Extra Trees modeling plan, and validation roadmap before implementation begins.

---

## 1. Coursework & Submission Requirements

From [`5.1 final project Description of Coursework_v3.0 202609(1).pdf`](5.1%20final%20project%20Description%20of%20Coursework_v3.0%20202609(1).pdf):

- **Course:** AIT301 — Advanced Machine Learning (Session `202609`, Lecturer: Zhang Yingqian, Xiamen University Malaysia)
- **Group Size:** 5 students
- **Submission Deadline:** **18:00, Week 12, 18 December 2026** (via Moodle)
- **Presentation & Demonstration:** **Week 14** (during class hours)
- **Required Deliverables:**
  1. Complete project source code
  2. Technical project report (**max 30 pages**, including Title, Abstract, Introduction, Methodology with novelty & member work segregation, Validation/Verification, Conclusion)
  3. Presentation slides & live demonstration
  4. **Marking rubric** attached with the submission

### Grading Breakdown (50% Total)

| Component | Item | Weight | Key Criteria for Top Marks |
| :--- | :--- | :---: | :--- |
| **1. Project Development (25%)** | Code quality | 10% | Fully functional, well-structured, well-documented |
| | ML algorithm implementation | 10% | Complete, enhanced, **novel** ML methods ("higher novelty = higher marks") |
| | Completeness & complexity | 5% | All core + extra functionalities implemented and working |
| **2. Report & Demo (25%)** | Project report | 10% | Clear, well-formatted, strong technical depth (≤ 30 pages) |
| | Presentation | 10% | High-quality slides, clear speech, good time management |
| | Demonstration | 5% | Fully functioning, logical application/research demo |

---

## 2. Unified Problem Statement & Literature Positioning

Plantations, mills, and planners need early warnings of **how much oil palm yield will drop, where (which district), and when**—both for short-term logistics (**1 month ahead**: workers, lorries, mill capacity) and longer-term drought mitigation (**3, 6, and 12 months ahead**: fertiliser, water management, supply planning).

### Why Existing Work Falls Short
| Reference | What They Did | Gap / Limitation | How Our Project Improves On It |
| :--- | :--- | :--- | :--- |
| **Khan et al. (2025)** (*Journal of Oil Palm Research*) | Predicted oil palm yield in Pahang using **weather data only**; **Extra Trees** performed best | No satellite canopy data; not cloud-aware | Add Sentinel-2 (`NDVI`, `NDRE`, `GCI`) + **Cloud-Aware Gate** |
| **Kamil et al. (2024)** (*Heliyon*, DOI: `10.1016/j.heliyon.2024.e35798`) | Analyzed MPOB monthly records (Jan 2015–Jun 2023); showed El Niño & La Niña over **0–23 month lags** cause nonlinear yield drops | Explanatory only (no forecasting); no local weather or satellite data | Turn into a **forecasting early-warning system** at **1, 3, 6, 12 months ahead** with local weather & satellite stress |
| **Khor et al. (2021)** (*Agronomy*, DOI: `10.3390/agronomy11112189`) | Built FFBI model correlating monthly FFB yield with **ONI** | National-level only ("yield will be low"); no district detail, no satellite, no uncertainty | **District-level** across **9 Johor districts** + **calibrated prediction intervals** (e.g., 90% confidence range) |

### Unified Causal Chain (Core Novelty)
Our model captures a four-stage physical chain across **9 districts in Johor**:

$$\text{Ocean Warming (NOAA ONI, lags 0–23m)} \longrightarrow \text{Local Rainfall & Temp (NASA POWER)} \longrightarrow \text{Canopy Stress (Sentinel-2, cloud-gated)} \longrightarrow \text{District Yield (MPOB, } t+1, t+3, t+6, t+12\text{)}$$

---

## 3. Data Pipeline (Pending Combined Dataset)

### Step 1: Data Sources
| Data Category | Variables / Signals | Purpose | Source | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Monthly Yield (Target)** | District FFB / oil palm yield | Ground-truth target across 9 Johor districts | MPOB | Available |
| **Weather** | Rainfall, temperature, etc. | Local growing conditions & drought stress | NASA POWER | Collected by teammate |
| **Palm Health & Cloud Cover** | `NDVI`, `NDRE`, `GCI`, `clear_pixels` | Canopy greenness/stress & monthly cloudiness | Sentinel-2 via Google Earth Engine | Downloading now |
| **El Niño Index** | Oceanic Niño Index (`ONI`) | Large-scale ENSO climate anomaly (0–23m lags) | NOAA website (free CSV) | Easy to download |

### Step 2: Unified Panel Table
Combine all four sources into **one master panel table (one row per district per month)**:
- Compute historical **ONI lags (0–23 months)** and **NASA POWER weather lags** before trimming to the MPOB/Sentinel-2 overlap window so we do not lose training rows to lag warm-up.
- Keep `clear_pixels` (or cloud fraction) as an explicit input for the cloud-aware gate rather than dropping or naively imputing cloudy months.

---

## 4. Modeling Architecture: Unified Extra Trees Backbone

**Yes — the same Extra Trees architecture powers both the cloud-aware short-term forecast and the El Niño multi-horizon early-warning system**, with two clean extensions: **multi-horizon targets** and **calibrated uncertainty intervals**.

### Step 3: Baselines
1. **Naive Persistence:** $\hat{y}_{t+h} = y_t$
2. **Khan et al. (2025) Weather-Only Baselines:** Linear Regression, Random Forest, Gradient Boosting, **Extra Trees**
3. **Khor-style ONI-Only Baseline:** Simple ONI-based yield regression (to show value of local weather + satellite + district features)
4. **Non-Gated Multimodal Extra Trees:** All features concatenated without cloud gating (ablation to isolate the gate's contribution)

### Step 4: Cloud-Aware Gated Extra Trees (Multi-Horizon + Uncertainty)

For each forecast horizon $h \in \{1, 3, 6, 12\}$ months ahead (direct multi-horizon Extra Trees, so each horizon learns its own lag structure):

1. **Climate & Weather Expert ($E_{\text{climate+wx}}$, Extra Trees Regressor):**
   - **Inputs:** NOAA `ONI` (current + lags up to 23 months, cumulative/extreme ENSO indicators), NASA POWER rainfall & temperature (current + lags), past yield lags ($y_t, y_{t-1}, \dots$), district identity, and seasonality (cyclical month).
   - **Role:** Dominates at longer horizons ($h = 3, 6, 12$) and during cloudy months.
2. **Satellite Expert ($E_{\text{satellite}}$, Extra Trees Regressor):**
   - **Inputs:** Sentinel-2 `NDVI`, `NDRE`, `GCI` (current + lags), district identity.
   - **Role:** Captures real-time palm canopy stress; strongest at short horizons ($h = 1, 3$) when skies are clear.
3. **Cloud-Aware Gate ($g_t \in [0, 1]$):**
   - **Inputs:** Monthly `clear_pixels` / cloud fraction (and optionally horizon $h$, since satellite signal naturally carries more weight at $h=1$ than $h=12$).
   - **Prediction:**
     $$\hat{y}_{t+h} = g_t \cdot E_{\text{satellite}}(x^{\text{sat}}_t) + (1 - g_t) \cdot E_{\text{climate+wx}}(x^{\text{wx+oni}}_t)$$
4. **Uncertainty Quantification (90% Prediction Intervals via Extra Trees + Conformal Prediction):**
   - Extract per-tree dispersion from `ExtraTreesRegressor.estimators_` (all individual randomized trees) and calibrate with **Conformal Prediction** on validation residuals.
   - Outputs actionable early-warning ranges per district (e.g., *"Mersing yield projected to drop 10–18% in 6 months with 90% confidence"*), with intervals automatically widening under heavy cloud cover or extreme El Niño anomalies.

---

## 5. Evaluation & Verification Plan

### Step 5: Temporal Out-of-Time Evaluation
- **General Future-Forecast Split:** Train on earlier years (e.g., `2021–2024`, or earlier if MPOB/GEE spans `2015+`), test on **`2025–2026`**.
- **2023–24 El Niño Early-Warning Event Test:** Train strictly *before* the event ends (e.g., through `2023`), and test whether the 3-, 6-, and 12-month forecasts anticipated the **2024–2026** lagged El Niño yield dip across the 9 Johor districts.
- **Metrics:**
  - Point accuracy: **MAE**, **RMSE**, **$R^2$** (overall, per district, and per horizon $h \in \{1, 3, 6, 12\}$)
  - Uncertainty quality: **Empirical Coverage** (target ~90%) & **Mean Interval Width**

### Step 6: Diagnostic & Stress Tests
1. **Fake-Cloud Stress Test:** Mask **20%**, **50%**, and **80%** of satellite data at test time and show our Cloud-Aware Gated Extra Trees stays accurate while non-gated models degrade sharply.
2. **Gate Behavior Check:** Verify gate weight $g_t$ drops in cloudy months (especially coastal **Mersing**) and shifts trust toward $E_{\text{climate+wx}}$.
3. **El Niño Lag Interpretability:** Inspect Extra Trees feature importances across horizons ($h = 1$ vs. $h = 3, 6, 12$) to confirm short horizons rely more on `NDVI`/`NDRE` + recent rain, while long horizons rely on `ONI` lags (6–23m) + cumulative rainfall deficits.

---

## 6. Next Steps (Action Checklist)

- [ ] **Confirm date ranges** of available MPOB yield data and Sentinel-2 export (e.g., 2015+ vs. 2021+)
- [ ] **Download NOAA ONI CSV** (free monthly ONI series, going back far enough to compute 0–23 month lags without losing training rows)
- [ ] **Receive & merge dataset** (`MPOB` + `NASA POWER` + `Sentinel-2` + `NOAA ONI`) into one district-month table
- [ ] **EDA & lag engineering:** Build ONI lags (0–23m), weather lags, yield lags, and verify zero future leakage
- [ ] **Implement baselines:** Persistence, Khan et al. (2025) models (LR, RF, GB, **Extra Trees**), ONI-only baseline, and non-gated combined Extra Trees
- [ ] **Implement Cloud-Aware Gated Multi-Horizon Extra Trees + Conformal Prediction Intervals** ($h \in \{1, 3, 6, 12\}$)
- [ ] **Run evaluations:** 2025–2026 future split, 2023–24 El Niño event test, 20%/50%/80% fake-cloud tests, and district-level heatmaps/plots
- [ ] **Build demo & visualizations** (Week 14) and **write ≤30-page report + slides** (due **18 Dec 2026, 18:00**)
