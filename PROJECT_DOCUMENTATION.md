# PROJECT DOCUMENTATION
## Smart Electricity Consumption Anomaly Detection System using Machine Learning

---

### 1. Introduction

With the expansion of smart grids and Advanced Metering Infrastructure (AMI), residential electricity meters generate minute-level load telemetry. Detecting irregular consumption spikes, unexpected nocturnal loads, or sudden peak-hour dropouts helps identify potential energy wastage, appliance anomalies, or metering discrepancies.

This project implements a dual-version unsupervised electricity anomaly detection system using **Isolation Forest**, backed by a **chronological synthetic evaluation benchmark**, a **SQLite security/persistence layer**, and an interactive **Streamlit** dashboard.

---

### 2. Problem Statement & Domain Integrity

1. **Absence of Ground-Truth Labels**: Real-world residential smart meter streams do not include verified fault labels. Conventional supervised classification accuracy cannot be computed on the raw dataset.
2. **Contextual vs. Point Anomalies**: A `3.5 kW` reading may be normal on a winter evening yet anomalous at `03:00 AM`, and a sudden drop to `0.05 kW` during evening peak hours is undetectable using simple static upper thresholds.
3. **Domain Guardrail**: Every anomaly flagged by this system represents a **statistical outlier** (`"Potential Anomaly"` / `"Unusual Consumption Pattern"`), never a confirmed physical electrical fault.

---

### 3. System Architecture & Modules

| Module | Responsibility |
| :--- | :--- |
| [preprocessing.py](preprocessing.py) | Semicolon CSV ingestion, `?` missing handling, type coercion, duplicate removal, chronological sorting, chronological splitting, V1 (6-feature) & V2 (15 causal feature) engineering, and strict schema/bounds validation. |
| [evaluation.py](evaluation.py) | Separate synthetic anomaly-injection benchmark on chronological validation/test copies, validation threshold tuning, contamination sweep, multi-algorithm comparison (Isolation Forest, LOF, One-Class SVM), and JSON report generation. |
| [train_model.py](train_model.py) | Safe status checker (`python train_model.py`) and reproducible V2 training/evaluation CLI (`--train-evaluate`) that preserves the V1 `.pkl` unmodified. |
| [prediction.py](prediction.py) | Validated V1 single-reading inference with plain-English explanations, fast single-pass V1 batch scoring, and V2 historical scoring with a strict `> 60` prior observation warm-up guard. |
| [database.py](database.py) | SQLite persistence (`users`, `consumption_checks`, `activity_logs`), `managed_db_connection` context manager, 9 performance indexes, PBKDF2-HMAC-SHA256 hashing (`100,000` iterations), RBAC checks, and env-driven bootstrap (`bootstrap_admin_from_env`). |
| [app.py](app.py) | Six-page Streamlit SaaS console with `@st.cache_resource` / `@st.cache_data` caching, lazy V2 loading, HTML escaping, Altair SVG visualizations, and CSV exports. |
| [test_integration.py](test_integration.py) | Isolated temporary-database integration suite covering DB init/indexes, auth/RBAC, preprocessing, V1/V2 prediction & edge cases, CSV export, and read-only production DB integrity. |

---

### 4. Dataset, Cleaning & Chronological Splitting

* **Source**: UCI Individual Household Electric Power Consumption (`household_power_consumption.txt`, 1-minute sampling).
* **Subset Processed**: First `100,000` rows (`2006-12-16 17:24:00` to `2007-02-24 04:03:00`).
* **Cleaning Results**: `8` missing rows (`?`) dropped, `0` negative power values, `0` unparseable timestamps, `0` duplicate timestamps → **`99,992` clean, strictly monotonic rows**.
* **Chronological Split (`70% / 15% / 15%`)**:
  * **Train**: `69,994` raw → `69,934` post-warmup (`2006-12-16 17:24:00` to `2007-02-03 08:03:00`) — unlabeled, zero synthetic injections.
  * **Validation**: `14,998` raw → `14,938` post-warmup (`2007-02-03 08:04:00` to `2007-02-13 18:01:00`).
  * **Test**: `15,000` raw → `14,940` post-warmup (`2007-02-13 18:02:00` to `2007-02-24 04:03:00`).

---

### 5. Versioned Feature Engineering (Zero Leakage)

#### Version 1 (`FEATURE_COLUMNS_V1` — 6 Features, Preserved)
`[Global_active_power, Hour, Day, Month, Day_of_Week, Weekend]` — stateless vector preserved for backward-compatible manual single-reading checks (`model/isolation_forest_model.pkl`, `100` trees, `contamination=0.05`, `random_state=42`).

#### Version 2 (`FEATURE_COLUMNS_V2` — 15 Causal Time-Series Features)
All rolling and lag features use `.shift(1)` or positive past offsets computed strictly within each chronological split:
1. Core & Calendar: `Global_active_power`, `Hour`, `Day_of_Week`, `Weekend`
2. Cyclical Hour: `Hour_Sin`, `Hour_Cos`
3. Causal Lags: `Power_Lag_1`, `Power_Lag_5`, `Power_Lag_60`
4. Causal Rolling Windows: `Rolling_Mean_15m`, `Rolling_Std_15m`, `Rolling_Mean_60m`
5. Deviations: `Power_Diff_1m`, `Deviation_From_Rolling_60m`, `Deviation_From_Hourly_Mean` (computed against hourly means fitted strictly on the training split via `fit_hourly_baseline()`).

---

### 6. Evaluation Methodology & Benchmark Results

Because raw residential telemetry lacks ground-truth labels, `evaluation.py` constructs **separate synthetic anomaly benchmarks** on copies of the validation (`621` injected anomalies / `4.16%`) and test (`604` injected anomalies / `4.04%`) splits using four spaced (`>= 75` rows apart) deterministic rules:
1. `nocturnal_surge` (`00:00–05:00`, `+3.5` to `+6.0 kW`)
2. `impulse_spike` (`3.0x–4.5x` single-minute surge)
3. `peak_drop` (`18:00–22:00`, drop to `0.02–0.12 kW`)
4. `sustained_plateau` (`5`-minute `+2.5` to `+4.0 kW` elevated block)

#### Untouched Test Benchmark Results (`14,940` Rows, `604` Synthetic Anomalies)

**Default Decision Boundary (`decision_function < 0.0`):**

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | FNR | Confusion Matrix (`TN/FP/FN/TP`) | Train (s) | Infer (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (V1 Baseline)** | **0.5344** | 0.4503 | **0.4888** | 0.9464 | **0.4909** | **0.0165** | 0.5497 | `14099 / 237 / 332 / 272` | — | **0.0796** |
| **Isolation Forest (V2 Tuned)** | 0.3228 | 0.9156 | 0.4773 | **0.9638** | 0.4121 | 0.0809 | 0.0844 | `13176 / 1160 / 51 / 553` | 1.3795 | 0.1460 |
| **LOF (V2 Scaled, `novelty=True`)** | 0.0459 | 0.4785 | 0.0837 | 0.5969 | 0.0586 | 0.4194 | 0.5215 | `8323 / 6013 / 315 / 289` | 11.0361 | 3.0602 |
| **One-Class SVM (V2 Scaled, 10k)** | 0.1867 | **0.9338** | 0.3112 | 0.9296 | 0.3798 | 0.1714 | **0.0662** | `11879 / 2457 / 40 / 564` | **0.4096** | 0.4142 |

**Validation-Tuned Threshold Results (Evaluated on Untouched Test):**

| Model | Tuned Threshold | Precision | Recall | F1-Score | FPR | FNR | Confusion Matrix (`TN/FP/FN/TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (V1)** | `0.008917` | **0.5048** | 0.5248 | **0.5146** | **0.0217** | 0.4752 | `14025 / 311 / 287 / 317` |
| **Isolation Forest (V2)** | `-0.013502` | 0.3629 | **0.7914** | 0.4977 | 0.0585 | **0.2086** | `13497 / 839 / 126 / 478` |
| **LOF (V2 Scaled)** | `-1.316046` | 0.0971 | 0.1126 | 0.1043 | 0.0441 | 0.8874 | `13704 / 632 / 536 / 68` |
| **One-Class SVM (V2, 10k)** | `-10.634117` | 0.3609 | 0.7235 | 0.4815 | 0.0540 | 0.2765 | `13562 / 774 / 167 / 437` |

**Contamination Sensitivity Sweep (V2 Isolation Forest on Test):**
* `0.01`: P=`0.2424`, R=`0.1192`, F1=`0.1598`, FPR=`0.0157`, FNR=`0.8808`
* `0.03`: P=`0.3065`, R=`0.7070`, F1=`0.4276`, FPR=`0.0674`, FNR=`0.2930`
* `0.05`: P=`0.2654`, R=`0.9768`, F1=`0.4174`, FPR=`0.1139`, FNR=`0.0232`
* `0.08`: P=`0.2103`, R=`0.9967`, F1=`0.3473`, FPR=`0.1577`, FNR=`0.0033`
* `0.10`: P=`0.1845`, R=`0.9967`, F1=`0.3114`, FPR=`0.1856`, FNR=`0.0033`

**Key Takeaways:**
* **No Universal Winner**: V1 delivers lower FPR (`0.0165`) and higher precision (`0.5344`), while V2 delivers substantially higher recall (`0.9156` vs `0.4503`) and ROC-AUC (`0.9638` vs `0.9464`) by capturing temporal context.
* **Why LOF Struggled**: In 15D scaled space across a 70-day winter span, LOF suffered from high-dimensional distance degradation and distribution shift (`41.94%` FPR, `3.06 s` inference).
* **Synthetic Disclaimer**: Results reflect synthetic anomaly injection over an unlabeled baseline (where natural outliers count as FP), **not** verified real-world fault detection accuracy.

---

### 7. Database Design & Security Architecture

* **Tables**: `users` (`username COLLATE NOCASE UNIQUE`, `password_hash`, `role`), `consumption_checks` (6 features, `prediction`, `anomaly_score`, `status`, `preset_name`), `activity_logs` (`event_type`, `details`, zero secrets).
* **Indexes (9 total)**: `idx_users_username`, `idx_checks_created_at`, `idx_checks_username`, `idx_checks_user_id_id`, `idx_checks_username_id`, `idx_checks_prediction`, `idx_logs_created_at`, `idx_logs_username`, `idx_logs_event_type`.
* **Security Controls**:
  * PBKDF2-HMAC-SHA256 (`100,000` iterations, 16-byte random salt, constant-time `secrets.compare_digest`).
  * Zero hardcoded demo passwords in automatic `init_db()`; optional `bootstrap_admin_from_env()` via environment variables.
  * `managed_db_connection()` guarantees commit/rollback and `conn.close()` in `finally`.
  * Strict parameterized SQL queries, numeric domain validation, `html.escape()` on rendered user/scope strings, and verbatim password handling (no `.strip()` on passwords).

---

### 8. Performance Optimization Results (`AppTest` on Isolated DB)

* **Key Optimizations**: Lazy V2 loading (`load_v2_historical_dataset()` runs only when V2 is selected), single-pass `predict_batch_v1()`, removal of import-time background prewarm thread, cached KPI/chart DataFrames (`get_overview_aggregates`, `get_analytics_diurnal_stats`), and vectorized Pandas aggregations (`nsmallest(5)` instead of full sort).
* **Measured Timings**:
  * Overview cold load: **`11.547 s` → `4.257 s`** (`-63.1%`; also `-28.1%` vs `5.924 s` Phase 1 baseline)
  * Overview warm rerun: **`0.323 s`**
  * Check Consumption: **`0.169 s`** (manual inference click: `0.255 s`)
  * Analytics: **`0.285 s`** | Anomaly Monitoring (V1): **`0.311 s`** | ML Model: **`0.220 s`** | Profile: **`0.128 s`**
  * Lazy V2 toggle in Anomaly Monitoring: **`2.197 s` cold / `0.420 s` warm**

---

### 9. Limitations & Future Scope

1. Ground-truth fault labels are unavailable; real-world fault detection accuracy cannot be established.
2. `100,000` observations cover only ~70 winter days (`Dec 2006 – Feb 2007`).
3. `OneClassSVM` required a `10,000`-row subsample for training practicality.
4. V2 requires `60` prior observations for lag/rolling context.
5. Future work includes multi-season evaluation, sub-metering disaggregation, sequence autoencoders, and alert webhooks.
