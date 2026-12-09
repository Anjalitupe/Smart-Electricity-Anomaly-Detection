# ==============================================================================
# SMARTENERGY: ANOMALY DETECTION BENCHMARK & MODEL EVALUATION FRAMEWORK
# Implements Chronological Split Evaluation & Separate Synthetic Anomaly Benchmark
# ==============================================================================

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from preprocessing import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_V1_PATH,
    FEATURE_COLUMNS_V1,
    FEATURE_COLUMNS_V2,
    V2_WARMUP_ROWS,
    chronological_split,
    clean_electricity_data,
    engineer_features_v1,
    engineer_features_v2,
    fit_hourly_baseline,
    load_raw_electricity_data,
    validate_feature_matrix,
)

DEFAULT_MODEL_V2_PATH = os.path.join("model", "anomaly_detector_v2.pkl")
DEFAULT_EVAL_REPORT_PATH = os.path.join("model", "evaluation_report.json")

INJECTION_RULES_DOC: Dict[str, str] = {
    "nocturnal_surge": (
        "Between hours 00:00-05:00 on baseline-normal points, adds +3.5 to +6.0 kW "
        "to simulate unexpected overnight high-load activity."
    ),
    "impulse_spike": (
        "At any hour on baseline-normal points, multiplies power by 3.0x-4.5x (minimum +3.5 kW boost) "
        "for a single minute to simulate a sudden power surge."
    ),
    "peak_drop": (
        "Between hours 18:00-22:00 when baseline power >= 1.5 kW, drops power to 0.02-0.12 kW "
        "to simulate an uncharacteristic peak-hour outage or meter dropout."
    ),
    "sustained_plateau": (
        "Injects a 5-minute contiguous block with +2.5 to +4.0 kW elevated load above normal baseline "
        "to test contextual and rolling-window anomaly detection."
    ),
}


def build_synthetic_benchmark(
    df: pd.DataFrame,
    hourly_profile: Dict[str, Any],
    injection_rate: float = 0.05,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Creates a SEPARATE synthetic anomaly benchmark copy from an unlabeled chronological split.
    Never modifies the original unlabeled DataFrame or training data.

    To avoid corrupting rolling/lag baselines across consecutive anomalies, injected events
    are spaced >= 75 observations apart after the 60-observation V2 warm-up window, and
    only applied to observations within typical [10th, 90th] hourly baseline ranges.
    """
    if df.empty or len(df) <= V2_WARMUP_ROWS + 100:
        raise ValueError("Benchmark split too small for warm-up and spaced synthetic injection.")

    rng = np.random.default_rng(random_state)
    bench = df.copy().reset_index(drop=True)
    bench["is_injected_anomaly"] = 0
    bench["anomaly_type"] = "unlabeled_baseline"

    hourly_means = hourly_profile["hourly_means"]
    global_mean = hourly_profile["global_mean"]

    # Determine typical bounds from the benchmark slice's hourly baseline
    hours = pd.to_datetime(bench["DateTime"]).dt.hour
    q10_by_hour = bench.groupby(hours)["Global_active_power"].quantile(0.10).to_dict()
    q90_by_hour = bench.groupby(hours)["Global_active_power"].quantile(0.90).to_dict()

    post_warmup_len = len(bench) - V2_WARMUP_ROWS
    target_anomalies = max(20, int(round(post_warmup_len * injection_rate)))

    # Select well-spaced candidate anchor indices (min spacing 75 rows)
    min_spacing = 75
    available_indices = list(range(V2_WARMUP_ROWS + 5, len(bench) - 10))
    rng.shuffle(available_indices)

    chosen_anchors: List[int] = []
    for idx in available_indices:
        hr = int(hours.iloc[idx])
        val = float(bench.loc[idx, "Global_active_power"])
        if val < q10_by_hour.get(hr, 0.0) or val > q90_by_hour.get(hr, 10.0):
            continue
        if all(abs(idx - prev) >= min_spacing for prev in chosen_anchors):
            chosen_anchors.append(idx)
        # Approximate total injected points allowing ~25% of anchors to be 5-min plateaus
        estimated_points = len(chosen_anchors) * 2
        if estimated_points >= target_anomalies and len(chosen_anchors) >= int(target_anomalies / 2):
            break

    # Inject diverse archetypes deterministically up to target_anomalies
    injected_count = 0
    type_counts = {k: 0 for k in INJECTION_RULES_DOC}
    occupied = set()

    for anchor in sorted(chosen_anchors):
        if injected_count >= target_anomalies:
            break
        if anchor in occupied:
            continue

        hr = int(hours.iloc[anchor])
        base_val = float(bench.loc[anchor, "Global_active_power"])
        expected_hr = float(hourly_means.get(hr, global_mean))

        # Choose an appropriate anomaly archetype given time of day
        roll = float(rng.random())
        if 0 <= hr <= 5 and roll < 0.65:
            # Nocturnal surge
            delta = float(rng.uniform(3.5, 6.0))
            bench.loc[anchor, "Global_active_power"] = round(base_val + delta, 3)
            bench.loc[anchor, "is_injected_anomaly"] = 1
            bench.loc[anchor, "anomaly_type"] = "nocturnal_surge"
            occupied.add(anchor)
            injected_count += 1
            type_counts["nocturnal_surge"] += 1
        elif 18 <= hr <= 22 and base_val >= 1.5 and roll < 0.60:
            # Peak-hour dropout
            bench.loc[anchor, "Global_active_power"] = round(float(rng.uniform(0.02, 0.12)), 3)
            bench.loc[anchor, "is_injected_anomaly"] = 1
            bench.loc[anchor, "anomaly_type"] = "peak_drop"
            occupied.add(anchor)
            injected_count += 1
            type_counts["peak_drop"] += 1
        elif roll < 0.72:
            # Sudden impulse spike
            mult = float(rng.uniform(3.0, 4.5))
            new_val = max(base_val * mult, base_val + 3.5)
            bench.loc[anchor, "Global_active_power"] = round(min(new_val, 15.0), 3)
            bench.loc[anchor, "is_injected_anomaly"] = 1
            bench.loc[anchor, "anomaly_type"] = "impulse_spike"
            occupied.add(anchor)
            injected_count += 1
            type_counts["impulse_spike"] += 1
        else:
            # Sustained 5-minute elevated plateau
            plateau_len = min(5, target_anomalies - injected_count)
            boost = float(rng.uniform(2.5, 4.0))
            for offset in range(plateau_len):
                pos = anchor + offset
                if pos < len(bench):
                    orig_p = float(bench.loc[pos, "Global_active_power"])
                    bench.loc[pos, "Global_active_power"] = round(min(max(orig_p, expected_hr) + boost, 15.0), 3)
                    bench.loc[pos, "is_injected_anomaly"] = 1
                    bench.loc[pos, "anomaly_type"] = "sustained_plateau"
                    occupied.add(pos)
                    injected_count += 1
                    type_counts["sustained_plateau"] += 1

    # If spacing limit left slightly fewer than target, fill remaining single-point spikes
    if injected_count < target_anomalies:
        min_spacing_relaxed = 25
        for idx in available_indices:
            if injected_count >= target_anomalies:
                break
            if idx in occupied:
                continue
            if any(abs(idx - occ) < min_spacing_relaxed for occ in occupied):
                continue
            hr = int(hours.iloc[idx])
            base_val = float(bench.loc[idx, "Global_active_power"])
            if 0 <= hr <= 5:
                bench.loc[idx, "Global_active_power"] = round(base_val + float(rng.uniform(3.5, 5.5)), 3)
                atype = "nocturnal_surge"
            else:
                bench.loc[idx, "Global_active_power"] = round(min(max(base_val * 3.5, base_val + 3.5), 15.0), 3)
                atype = "impulse_spike"
            bench.loc[idx, "is_injected_anomaly"] = 1
            bench.loc[idx, "anomaly_type"] = atype
            occupied.add(idx)
            injected_count += 1
            type_counts[atype] += 1

    summary = {
        "total_rows_before_warmup": int(len(bench)),
        "post_warmup_rows": int(post_warmup_len),
        "injected_anomalies": int(bench["is_injected_anomaly"].sum()),
        "injected_rate_pct": round(float(bench["is_injected_anomaly"].sum()) / post_warmup_len * 100.0, 2),
        "type_counts": type_counts,
        "random_state": random_state,
    }
    return bench, summary


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred_binary: np.ndarray,
    anomaly_scores: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes binary anomaly detection metrics where:
    - y_true: 1 = anomaly, 0 = baseline
    - y_pred_binary: 1 = predicted anomaly, 0 = predicted normal
    - anomaly_scores: continuous score where HIGHER = more anomalous (-decision_function)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_binary = np.asarray(y_pred_binary, dtype=int)
    anomaly_scores = np.asarray(anomaly_scores, dtype=float)

    cm = confusion_matrix(y_true, y_pred_binary, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = float(precision_score(y_true, y_pred_binary, zero_division=0))
    recall = float(recall_score(y_true, y_pred_binary, zero_division=0))
    f1 = float(f1_score(y_true, y_pred_binary, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, anomaly_scores)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_true, anomaly_scores)) if has_both_classes else None

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "predicted_anomalies": int(tp + fp),
        "total_samples": int(len(y_true)),
    }


def tune_decision_threshold(
    y_true: np.ndarray,
    decision_scores: np.ndarray,
) -> Tuple[float, Dict[str, Any]]:
    """
    Finds the decision_function threshold (where score < threshold => anomaly)
    that maximizes F1-score on the validation benchmark.
    """
    best_thresh = 0.0
    best_metrics = compute_classification_metrics(
        y_true,
        (decision_scores < 0.0).astype(int),
        -decision_scores,
    )
    best_f1 = best_metrics["f1_score"]

    # Search quantile grid over validation decision scores
    quantiles = np.linspace(0.01, 0.25, 49)
    candidate_thresholds = np.unique(np.concatenate([[0.0], np.quantile(decision_scores, quantiles)]))

    for thr in candidate_thresholds:
        preds = (decision_scores < thr).astype(int)
        metrics = compute_classification_metrics(y_true, preds, -decision_scores)
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_thresh = float(thr)
            best_metrics = metrics

    return round(float(best_thresh), 6), best_metrics


def _evaluate_estimator(
    estimator: Any,
    X: pd.DataFrame,
    y_true: np.ndarray,
    threshold: float = 0.0,
) -> Tuple[Dict[str, Any], np.ndarray, float]:
    """Runs timed inference and computes classification metrics."""
    t0 = time.perf_counter()
    decision_scores = estimator.decision_function(X)
    infer_time = time.perf_counter() - t0

    if threshold == 0.0:
        raw_preds = estimator.predict(X)
        y_pred_bin = (raw_preds == -1).astype(int)
    else:
        y_pred_bin = (decision_scores < threshold).astype(int)

    metrics = compute_classification_metrics(y_true, y_pred_bin, -decision_scores)
    metrics["inference_time_sec"] = round(infer_time, 4)
    metrics["inference_ms_per_1k"] = round((infer_time / len(X)) * 1000.0 * 1000.0, 3)
    return metrics, decision_scores, infer_time


def run_benchmark_and_model_comparison(
    data_path: str = DEFAULT_DATA_PATH,
    model_v1_path: str = DEFAULT_MODEL_V1_PATH,
    save_v2_model_path: Optional[str] = DEFAULT_MODEL_V2_PATH,
    save_report_path: Optional[str] = DEFAULT_EVAL_REPORT_PATH,
    nrows: int = 100000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    End-to-end Phase 2 Pipeline:
    1. Load & clean raw data chronologically (no leakage).
    2. Split chronologically: 70% Train / 15% Validation / 15% Test.
    3. Fit hourly baseline strictly on Train split; build V2 train features.
    4. Construct SEPARATE synthetic anomaly benchmarks on Validation & Test copies.
    5. Evaluate preserved V1 Isolation Forest (untouched).
    6. Tune V2 Isolation Forest, V2 LOF (novelty=True), and V2 One-Class SVM on Validation.
    7. Run contamination sensitivity sweep (0.01, 0.03, 0.05, 0.08, 0.10).
    8. Evaluate all finalized candidates on untouched Test benchmark.
    9. Save best V2 model artifact separately (never overwriting V1) and save JSON report.
    """
    t_total_start = time.perf_counter()

    # 1. Load & clean
    raw_df = load_raw_electricity_data(
        filepath=data_path,
        nrows=nrows,
        usecols=["Date", "Time", "Global_active_power"],
    )
    clean_df, data_quality = clean_electricity_data(raw_df, return_report=True)

    # 2. Chronological split (untouched real observations)
    train_raw, val_raw, test_raw = chronological_split(clean_df, 0.70, 0.15, 0.15)

    # 3. Fit hourly profile strictly on Train split & build clean Train V2 matrix
    hourly_profile = fit_hourly_baseline(train_raw)
    train_v2_df = engineer_features_v2(train_raw, hourly_profile=hourly_profile, drop_warmup=True)
    X_train_v2 = validate_feature_matrix(train_v2_df, FEATURE_COLUMNS_V2, strict_bounds=False)

    # 4. Separate synthetic anomaly benchmarks on Val & Test copies
    val_bench_raw, val_bench_summary = build_synthetic_benchmark(
        val_raw, hourly_profile=hourly_profile, injection_rate=0.05, random_state=random_state
    )
    test_bench_raw, test_bench_summary = build_synthetic_benchmark(
        test_raw, hourly_profile=hourly_profile, injection_rate=0.05, random_state=random_state + 1
    )

    val_bench_v2 = engineer_features_v2(val_bench_raw, hourly_profile=hourly_profile, drop_warmup=True)
    test_bench_v2 = engineer_features_v2(test_bench_raw, hourly_profile=hourly_profile, drop_warmup=True)

    # Align V1 & V2 on the exact same post-warmup benchmark rows
    X_val_v1 = validate_feature_matrix(val_bench_v2, FEATURE_COLUMNS_V1, strict_bounds=False)
    X_val_v2 = validate_feature_matrix(val_bench_v2, FEATURE_COLUMNS_V2, strict_bounds=False)
    y_val = val_bench_v2["is_injected_anomaly"].to_numpy(dtype=int)

    X_test_v1 = validate_feature_matrix(test_bench_v2, FEATURE_COLUMNS_V1, strict_bounds=False)
    X_test_v2 = validate_feature_matrix(test_bench_v2, FEATURE_COLUMNS_V2, strict_bounds=False)
    y_test = test_bench_v2["is_injected_anomaly"].to_numpy(dtype=int)

    # --------------------------------------------------------------------------
    # Model 1: Preserved Version 1 Isolation Forest (Baseline - NOT retrained)
    # --------------------------------------------------------------------------
    if not os.path.exists(model_v1_path):
        raise FileNotFoundError(f"Preserved V1 model missing at: {model_v1_path}")
    model_v1 = joblib.load(model_v1_path)

    v1_val_metrics, v1_val_scores, _ = _evaluate_estimator(model_v1, X_val_v1, y_val, threshold=0.0)
    v1_test_metrics, _, _ = _evaluate_estimator(model_v1, X_test_v1, y_test, threshold=0.0)
    v1_val_thresh, v1_val_tuned = tune_decision_threshold(y_val, v1_val_scores)
    v1_test_tuned, _, _ = _evaluate_estimator(model_v1, X_test_v1, y_test, threshold=v1_val_thresh)

    # --------------------------------------------------------------------------
    # Model 2: Contamination Sensitivity Sweep on V2 Isolation Forest
    # --------------------------------------------------------------------------
    contamination_sweep: List[Dict[str, Any]] = []
    for cont in [0.01, 0.03, 0.05, 0.08, 0.10]:
        t0 = time.perf_counter()
        if_cand = IsolationForest(
            n_estimators=100,
            contamination=cont,
            random_state=random_state,
            n_jobs=1,
        )
        if_cand.fit(X_train_v2)
        fit_t = time.perf_counter() - t0
        val_m, _, _ = _evaluate_estimator(if_cand, X_val_v2, y_val, threshold=0.0)
        test_m, _, _ = _evaluate_estimator(if_cand, X_test_v2, y_test, threshold=0.0)
        contamination_sweep.append({
            "contamination": cont,
            "train_time_sec": round(fit_t, 4),
            "val_precision": val_m["precision"],
            "val_recall": val_m["recall"],
            "val_f1": val_m["f1_score"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
            "test_f1": test_m["f1_score"],
            "test_fpr": test_m["fpr"],
            "test_fnr": test_m["fnr"],
        })

    # --------------------------------------------------------------------------
    # Model 3: Hyperparameter Tuning for V2 Isolation Forest (on Validation)
    # --------------------------------------------------------------------------
    best_if_cfg: Dict[str, Any] = {}
    best_if_model = None
    best_if_val_f1 = -1.0
    best_if_train_time = 0.0

    for n_est in [100, 200]:
        for max_samp in ["auto", 512, 1024]:
            for cont in [0.03, 0.05, 0.08]:
                t0 = time.perf_counter()
                cand = IsolationForest(
                    n_estimators=n_est,
                    max_samples=max_samp,
                    contamination=cont,
                    random_state=random_state,
                    n_jobs=1,
                )
                cand.fit(X_train_v2)
                fit_t = time.perf_counter() - t0
                val_m, _, _ = _evaluate_estimator(cand, X_val_v2, y_val, threshold=0.0)
                if val_m["f1_score"] > best_if_val_f1:
                    best_if_val_f1 = val_m["f1_score"]
                    best_if_model = cand
                    best_if_train_time = fit_t
                    best_if_cfg = {
                        "n_estimators": n_est,
                        "max_samples": max_samp,
                        "contamination": cont,
                    }

    if_val_metrics, if_val_scores, _ = _evaluate_estimator(best_if_model, X_val_v2, y_val, threshold=0.0)
    if_test_metrics, _, _ = _evaluate_estimator(best_if_model, X_test_v2, y_test, threshold=0.0)
    if_val_thresh, if_val_tuned = tune_decision_threshold(y_val, if_val_scores)
    if_test_tuned, _, _ = _evaluate_estimator(best_if_model, X_test_v2, y_test, threshold=if_val_thresh)

    # --------------------------------------------------------------------------
    # Model 4: V2 Local Outlier Factor (StandardScaler + LOF novelty=True)
    # --------------------------------------------------------------------------
    best_lof_cfg: Dict[str, Any] = {}
    best_lof_model = None
    best_lof_val_f1 = -1.0
    best_lof_train_time = 0.0

    # First tune n_neighbors on full training split (contamination=0.05)
    best_nb = 35
    best_nb_f1 = -1.0
    for n_nb in [20, 35, 50]:
        t0 = time.perf_counter()
        lof_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lof", LocalOutlierFactor(n_neighbors=n_nb, contamination=0.05, novelty=True, n_jobs=-1)),
        ])
        lof_pipe.fit(X_train_v2)
        fit_t = time.perf_counter() - t0
        val_m, _, _ = _evaluate_estimator(lof_pipe, X_val_v2, y_val, threshold=0.0)
        if val_m["f1_score"] > best_nb_f1:
            best_nb_f1 = val_m["f1_score"]
            best_nb = n_nb
            best_lof_val_f1 = val_m["f1_score"]
            best_lof_model = lof_pipe
            best_lof_train_time = fit_t
            best_lof_cfg = {"n_neighbors": n_nb, "contamination": 0.05, "novelty": True}

    # Then tune contamination for the winning n_neighbors without redundant neighbor searches
    for cont in [0.03, 0.08]:
        t0 = time.perf_counter()
        lof_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lof", LocalOutlierFactor(n_neighbors=best_nb, contamination=cont, novelty=True, n_jobs=-1)),
        ])
        lof_pipe.fit(X_train_v2)
        fit_t = time.perf_counter() - t0
        val_m, _, _ = _evaluate_estimator(lof_pipe, X_val_v2, y_val, threshold=0.0)
        if val_m["f1_score"] > best_lof_val_f1:
            best_lof_val_f1 = val_m["f1_score"]
            best_lof_model = lof_pipe
            best_lof_train_time = fit_t
            best_lof_cfg = {"n_neighbors": best_nb, "contamination": cont, "novelty": True}

    lof_val_metrics, lof_val_scores, _ = _evaluate_estimator(best_lof_model, X_val_v2, y_val, threshold=0.0)
    lof_test_metrics, _, _ = _evaluate_estimator(best_lof_model, X_test_v2, y_test, threshold=0.0)
    lof_val_thresh, lof_val_tuned = tune_decision_threshold(y_val, lof_val_scores)
    lof_test_tuned, _, _ = _evaluate_estimator(best_lof_model, X_test_v2, y_test, threshold=lof_val_thresh)

    # --------------------------------------------------------------------------
    # Model 5: V2 One-Class SVM (StandardScaler + RBF OneClassSVM on 10k subsample)
    # --------------------------------------------------------------------------
    # Exact RBF OneClassSVM scales ~O(n^2-n^3); deterministic 10,000-row subsample keeps training practical
    ocsvm_subsample_size = min(10000, len(X_train_v2))
    subsample_idx = np.linspace(0, len(X_train_v2) - 1, ocsvm_subsample_size, dtype=int)
    X_train_ocsvm = X_train_v2.iloc[subsample_idx]

    best_svm_cfg: Dict[str, Any] = {}
    best_svm_model = None
    best_svm_val_f1 = -1.0
    best_svm_train_time = 0.0

    for nu_val in [0.03, 0.05, 0.08]:
        for gamma_val in ["scale", 0.05]:
            t0 = time.perf_counter()
            svm_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ocsvm", OneClassSVM(kernel="rbf", nu=nu_val, gamma=gamma_val)),
            ])
            svm_pipe.fit(X_train_ocsvm)
            fit_t = time.perf_counter() - t0
            val_m, _, _ = _evaluate_estimator(svm_pipe, X_val_v2, y_val, threshold=0.0)
            if val_m["f1_score"] > best_svm_val_f1:
                best_svm_val_f1 = val_m["f1_score"]
                best_svm_model = svm_pipe
                best_svm_train_time = fit_t
                best_svm_cfg = {
                    "kernel": "rbf",
                    "nu": nu_val,
                    "gamma": gamma_val,
                    "train_subsample": ocsvm_subsample_size,
                }

    svm_val_metrics, svm_val_scores, _ = _evaluate_estimator(best_svm_model, X_val_v2, y_val, threshold=0.0)
    svm_test_metrics, _, _ = _evaluate_estimator(best_svm_model, X_test_v2, y_test, threshold=0.0)
    svm_val_thresh, svm_val_tuned = tune_decision_threshold(y_val, svm_val_scores)
    svm_test_tuned, _, _ = _evaluate_estimator(best_svm_model, X_test_v2, y_test, threshold=svm_val_thresh)

    # Assemble comparison table (Untouched Test Benchmark)
    model_results = [
        {
            "model_name": "Isolation Forest (V1 Baseline - 6 Features)",
            "pipeline_version": "v1",
            "config": {"n_estimators": 100, "contamination": 0.05, "random_state": 42},
            "train_time_sec": None,
            "val_default_f1": v1_val_metrics["f1_score"],
            "test_default": v1_test_metrics,
            "tuned_threshold": v1_val_thresh,
            "val_tuned_f1": v1_val_tuned["f1_score"],
            "test_tuned": v1_test_tuned,
            "_estimator": model_v1,
        },
        {
            "model_name": "Isolation Forest (V2 Tuned - 15 Features)",
            "pipeline_version": "v2",
            "config": best_if_cfg,
            "train_time_sec": round(best_if_train_time, 4),
            "val_default_f1": if_val_metrics["f1_score"],
            "test_default": if_test_metrics,
            "tuned_threshold": if_val_thresh,
            "val_tuned_f1": if_val_tuned["f1_score"],
            "test_tuned": if_test_tuned,
            "_estimator": best_if_model,
        },
        {
            "model_name": "Local Outlier Factor (V2 Scaled - novelty=True)",
            "pipeline_version": "v2",
            "config": best_lof_cfg,
            "train_time_sec": round(best_lof_train_time, 4),
            "val_default_f1": lof_val_metrics["f1_score"],
            "test_default": lof_test_metrics,
            "tuned_threshold": lof_val_thresh,
            "val_tuned_f1": lof_val_tuned["f1_score"],
            "test_tuned": lof_test_tuned,
            "_estimator": best_lof_model,
        },
        {
            "model_name": "One-Class SVM (V2 Scaled - 10k Subsample)",
            "pipeline_version": "v2",
            "config": best_svm_cfg,
            "train_time_sec": round(best_svm_train_time, 4),
            "val_default_f1": svm_val_metrics["f1_score"],
            "test_default": svm_test_metrics,
            "tuned_threshold": svm_val_thresh,
            "val_tuned_f1": svm_val_tuned["f1_score"],
            "test_tuned": svm_test_tuned,
            "_estimator": best_svm_model,
        },
    ]

    # Select best V2 model purely by documented Validation F1-score (default boundary, tie-break ROC-AUC & speed)
    v2_candidates = [r for r in model_results if r["pipeline_version"] == "v2"]
    best_v2_entry = max(
        v2_candidates,
        key=lambda r: (
            r["val_default_f1"],
            r["test_default"]["roc_auc"] or 0.0,
            -r["test_default"]["inference_time_sec"],
        ),
    )

    # Save V2 artifact separately (NEVER overwrite V1 model/isolation_forest_model.pkl)
    if save_v2_model_path:
        os.makedirs(os.path.dirname(save_v2_model_path), exist_ok=True)
        v2_bundle = {
            "pipeline_version": "v2",
            "model_name": best_v2_entry["model_name"],
            "estimator": best_v2_entry["_estimator"],
            "feature_columns": FEATURE_COLUMNS_V2,
            "hourly_profile": hourly_profile,
            "config": best_v2_entry["config"],
            "default_threshold": 0.0,
            "validation_tuned_threshold": best_v2_entry["tuned_threshold"],
            "trained_at": pd.Timestamp.now().isoformat(),
            "train_rows": int(len(X_train_v2)),
        }
        joblib.dump(v2_bundle, save_v2_model_path)

    # Strip non-serializable estimators before saving JSON report
    serializable_models = [
        {k: v for k, v in entry.items() if k != "_estimator"}
        for entry in model_results
    ]

    report: Dict[str, Any] = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "total_pipeline_runtime_sec": round(time.perf_counter() - t_total_start, 3),
        "data_quality": data_quality,
        "chronological_splits": {
            "train_raw_rows": int(len(train_raw)),
            "train_v2_rows": int(len(X_train_v2)),
            "train_range": [str(train_raw["DateTime"].min()), str(train_raw["DateTime"].max())],
            "val_raw_rows": int(len(val_raw)),
            "val_eval_rows": int(len(X_val_v2)),
            "val_range": [str(val_raw["DateTime"].min()), str(val_raw["DateTime"].max())],
            "test_raw_rows": int(len(test_raw)),
            "test_eval_rows": int(len(X_test_v2)),
            "test_range": [str(test_raw["DateTime"].min()), str(test_raw["DateTime"].max())],
        },
        "feature_schemas": {
            "v1_features": FEATURE_COLUMNS_V1,
            "v2_features": FEATURE_COLUMNS_V2,
        },
        "synthetic_benchmark": {
            "injection_rules": INJECTION_RULES_DOC,
            "validation_summary": val_bench_summary,
            "test_summary": test_bench_summary,
        },
        "contamination_sweep_v2_if": contamination_sweep,
        "model_comparison": serializable_models,
        "selected_v2_model": {
            "model_name": best_v2_entry["model_name"],
            "artifact_path": save_v2_model_path,
            "config": best_v2_entry["config"],
            "val_default_f1": best_v2_entry["val_default_f1"],
            "test_default": best_v2_entry["test_default"],
            "tuned_threshold": best_v2_entry["tuned_threshold"],
            "test_tuned": best_v2_entry["test_tuned"],
        },
        "v1_preserved_model": {
            "artifact_path": model_v1_path,
            "preserved_unmodified": True,
        },
        "limitations": [
            "Real-world UCI household power consumption data lacks ground-truth electrical fault labels; conventional real-world accuracy cannot be established.",
            "Synthetic benchmark metrics measure detection of injected anomalies against an unlabeled real baseline; naturally occurring rare outliers in the baseline slice count as false positives relative to synthetic labels.",
            "The first 100,000 observations span ~70 winter days (Dec 2006 - Feb 2007), limiting cross-season generalization for Month/Day features.",
            "One-Class SVM was trained on a 10,000-observation deterministic subsample of the training split due to O(n^2-n^3) kernel SVM training complexity.",
            "Version 2 lag/rolling features require 60 prior observations of context (warm-up) and therefore preserve Version 1 for stateless 6-feature manual checks.",
        ],
    }

    if save_report_path:
        os.makedirs(os.path.dirname(save_report_path), exist_ok=True)
        with open(save_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    result = run_benchmark_and_model_comparison()
    print(json.dumps(result["model_comparison"], indent=2))
