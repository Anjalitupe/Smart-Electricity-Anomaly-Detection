# Smart Electricity Consumption Anomaly Detection System

An unsupervised Machine Learning energy telemetry monitoring, benchmarking, and anomaly detection console built with **Python**, **Scikit-Learn**, **SQLite**, **Altair**, and **Streamlit** for Master of Computer Applications (MCA).

---

## Project Overview & Objectives

Residential smart meter streams exhibit strong daily and weekly rhythms, yet real-world household electricity datasets rarely contain ground-truth equipment fault labels. Standard static power thresholds either trigger false alarms during legitimate evening peaks or miss contextual anomalies (such as elevated draw at `03:00 AM` or sudden drops during evening peaks).

This system combines **two complementary unsupervised ML pipelines**, a **separate synthetic anomaly benchmark**, and a **role-based Streamlit operations console**:

1. **Ingest & Clean**: Load `100,000` raw 1-minute readings from the UCI Household Electric Power Consumption dataset (`99,992` valid, duplicate-free, chronologically ordered observations).
2. **Versioned Feature Pipelines**:
   - **Version 1 (Preserved 6-Feature Stateless Interface)**: `Global_active_power`, `Hour`, `Day`, `Month`, `Day_of_Week`, `Weekend` for single-reading manual checks and baseline monitoring.
   - **Version 2 (15-Feature Causal Time-Series Pipeline)**: Adds cyclical hour encodings, strictly causal past lags (`1`, `5`, `60` min), causal rolling baselines (`15m`, `60m`), 1-minute diffs, and training-fit hourly deviations (requires `60` prior observations; zero future leakage).
3. **Separate Synthetic Anomaly Benchmark**: Evaluates **Isolation Forest (V1 & V2)**, **Local Outlier Factor (`novelty=True`)**, and **One-Class SVM** across chronological `70% / 15% / 15%` splits on a separate synthetic injection benchmark.
4. **Interactive SaaS Console**: Six-page Streamlit dashboard with PBKDF2-HMAC-SHA256 authentication, RBAC (`Administrator` vs operator/analyst roles), persistent SQLite check history, lazy V2 time-series loading, and CSV exports.

> **Domain & Evaluation Notice:** Detected **"Potential Anomalies"** indicate statistical deviations from historical patterns—not confirmed physical electrical faults. Similarly, synthetic benchmark metrics evaluate detection of injected anomalies and **do not represent verified real-world fault detection accuracy**.

---

## Technologies Used

* **Language:** Python `3.14` (compatible with Python `3.10+`)
* **Data Processing:** `pandas==3.0.6`, `numpy==2.5.3`
* **Machine Learning:** `scikit-learn==1.9.1`, `joblib==1.6.0`
* **Web Dashboard & Charts:** `streamlit==1.64.0`, `altair==6.4.0`
* **Persistence & Security:** SQLite 3 (`sqlite3`), PBKDF2-HMAC-SHA256 (`hashlib` + `secrets`, 100,000 iterations)

---

## Six Dashboard Pages & Features

1. **Overview**: Executive KPI band (`99,992` observations, mean/peak load, anomaly rate), hourly composite Altair trend with anomaly markers, top-5 outlier feed, diurnal/hourly/ratio bar charts, and automated insights.
2. **Check Consumption**: Quick scenario presets, validated 6-feature manual prediction form (Version 1 backward-compatible), decision score & contextual explanation, persistent SQLite check history (user-scoped for operators/analysts, toggleable system-wide audit view for administrators), and CSV history export.
3. **Analytics**: Interactive time-range (`All 100k`, `30 Days`, `7 Days`, `24 Hours`), metric (`Global Active Power` / `Anomaly Decision Score`), and resampling (`1h` / `30min`) controls with diurnal and day-of-week comparisons.
4. **Anomaly Monitoring**: Surveillance console with severity tiers (`Tier 1–3` by score quartiles), hour/severity/sort/limit filters, **lazy-loaded toggle between Version 1 and Version 2 (60-observation warm-up guarded)**, scatter plot, and CSV export (`Export Filtered Anomalies to CSV`).
5. **ML Model**: Two tabs—**Architecture & Features** (pipeline stages + V1/V2 feature dictionaries) and **Model Evaluation & Benchmark** (chronological split stats, model comparison table with Default vs Validation-Tuned toggle, contamination sensitivity chart, confusion matrix, and limitations).
6. **Profile**: Authenticated operator session details, role metadata, ML model artifact diagnostics, and SQLite/dataset health metrics.

---

## Machine Learning Pipelines & Benchmark Summary

### Version 1 vs Version 2
* **Version 1 (`model/isolation_forest_model.pkl`)**: `IsolationForest(n_estimators=100, contamination=0.05, random_state=42)` on 6 features. Fast, stateless, and preserved unmodified for manual single-reading checks.
* **Version 2 (`model/anomaly_detector_v2.pkl`)**: `IsolationForest(n_estimators=200, max_samples=512, contamination=0.03, random_state=42)` on 15 causal time-series features (selected by validation F1 over LOF and One-Class SVM).

### Untouched Test Split — Synthetic Anomaly Benchmark (`14,940` rows, `604` injected anomalies / `4.04%`)

| Model (Default `0.0` Boundary) | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Infer (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (V1 Baseline - 6 Features)** | **0.5344** | 0.4503 | **0.4888** | 0.9464 | **0.4909** | **0.0165** | 0.5497 | **0.0796** |
| **Isolation Forest (V2 Tuned - 15 Features)** | 0.3228 | 0.9156 | 0.4773 | **0.9638** | 0.4121 | 0.0809 | 0.0844 | 0.1460 |
| **Local Outlier Factor (V2 Scaled, `novelty=True`)** | 0.0459 | 0.4785 | 0.0837 | 0.5969 | 0.0586 | 0.4194 | 0.5215 | 3.0602 |
| **One-Class SVM (V2 Scaled, 10k Subsample)** | 0.1867 | **0.9338** | 0.3112 | 0.9296 | 0.3798 | 0.1714 | **0.0662** | 0.4142 |

**Scientific Interpretation (Why V2 is Not Universally Better Than V1):**
* **V1** achieves higher Precision (`0.5344`), lower False Positive Rate (`0.0165`), and slightly higher F1 (`0.4888` vs `0.4773`; `0.5146` vs `0.4977` after validation threshold tuning), making it preferable for low-false-alarm, stateless point checks.
* **V2** achieves much higher Recall (`0.9156` vs `0.4503`), dramatically lower False Negative Rate (`0.0844` vs `0.5497`), and the highest ROC-AUC (`0.9638`), making it stronger at catching contextual drops and sustained shifts when `60` prior observations are available.

---

## Dataset & Obtaining the Data

The raw UCI dataset (`data/household_power_consumption.txt`, ~133 MB) is excluded from Git via `.gitignore` because it exceeds GitHub's 100 MB file limit (it remains preserved locally).

To obtain the dataset on a fresh clone:
1. Download **Individual Household Electric Power Consumption** from the UCI Machine Learning Repository: `https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption`
2. Extract `household_power_consumption.txt` into the `data/` directory (`data/household_power_consumption.txt`).

**Cleaning & Split Summary (First `100,000` rows):**
* Raw period: `2006-12-16 17:24:00` to `2007-02-24 04:03:00` (`8` missing `?` rows dropped → `99,992` clean, duplicate-free chronological rows).
* Chronological split (`70% / 15% / 15%`): Train `69,934`, Validation `14,938`, Test `14,940` post-warmup observations.

---

## System Architecture

```text
UCI Raw Dataset (data/household_power_consumption.txt)
        │
        ▼
[preprocessing.py] ──► Cleaning, Validation & Chronological Split
        │
        ├──► V1 (6 Stateless Features) ──► model/isolation_forest_model.pkl
        │                                         │
        └──► V2 (15 Causal Lag/Rolling Features) ─┼─► [evaluation.py] ──► model/anomaly_detector_v2.pkl
                                                  │                    └─► model/evaluation_report.json
                                                  ▼
                                         [prediction.py] (Validation + Explanations)
                                                  │
                                                  ▼
[database.py] (SQLite + PBKDF2 + RBAC) ◄───► [app.py] (6-Page Streamlit Dashboard)
```

---

## Installation & Setup

1. **Create & activate a virtual environment:**
   * Windows (PowerShell):
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * Linux/macOS:
     ```bash
     python -m venv venv
     source venv/bin/activate
     ```
2. **Install verified dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Optional fresh-database administrator bootstrap (only when starting without an existing `smartenergy.db`):**
   Copy `.env.example` or export environment variables, then initialize the database:
   ```powershell
   $env:SMARTENERGY_ADMIN_USER="admin"
   $env:SMARTENERGY_ADMIN_PASSWORD="your-strong-password"
   python -c "import database as db; db.init_db(); db.bootstrap_admin_from_env()"
   ```

---

## Exact Commands to Run

```bash
# 1. Check preserved V1 & V2 model/dataset artifact status
python train_model.py

# 2. (Optional) Reproduce V2 training & synthetic benchmark evaluation
python train_model.py --train-evaluate

# 3. Run V1 CLI prediction verification
python prediction.py

# 4. Run full isolated integration, security, RBAC & CSV export tests
python test_integration.py

# 5. Launch the Streamlit web dashboard
streamlit run app.py
```

---

## Exploratory Visualizations (Project Artifacts in `graphs/`)

The following actual generated plots are included in `graphs/`:

| Time-Series Power Consumption | Average Consumption by Hour |
| :---: | :---: |
| ![Electricity Consumption Over Time](graphs/electricity_consumption_over_time.png) | ![Average Consumption by Hour](graphs/average_consumption_by_hour.png) |

| Consumption Distribution | Normal vs. Anomaly Readings |
| :---: | :---: |
| ![Electricity Consumption Distribution](graphs/electricity_consumption_distribution.png) | ![Normal vs Anomaly](graphs/normal_vs_anomaly.png) |

| Anomalies by Hour | Anomaly Percentage by Hour |
| :---: | :---: |
| ![Anomalies by Hour](graphs/anomalies_by_hour.png) | ![Anomaly Percentage by Hour](graphs/anomaly_percentage_by_hour.png) |

---

## Limitations & Future Scope

* **Limitations:**
  1. No ground-truth electrical fault labels exist in the UCI dataset; conventional real-world accuracy cannot be measured.
  2. Synthetic benchmark precision is conservative because naturally occurring rare outliers in the unlabeled baseline count as false positives against synthetic labels.
  3. The processed `100,000`-row subset covers ~70 winter days (`Dec 2006 – Feb 2007`), limiting cross-season generalization.
  4. `OneClassSVM` used a `10,000`-row deterministic training subsample due to $O(n^2\text{--}n^3)$ kernel scaling.
  5. Version 2 requires `60` prior observations for warm-up, so Version 1 remains necessary for stateless single-reading checks.
* **Future Scope:** Multi-year seasonal retraining, sub-metering appliance attribution (`Sub_metering_1..3`), sequential LSTM/Autoencoder models, and webhook/MQTT operational alerting.
