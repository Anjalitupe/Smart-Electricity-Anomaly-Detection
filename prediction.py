# ==============================================================================
# SMARTENERGY: PREDICTION & EXPLANATION ENGINE
# Supports Version 1 (Stateless 6-Feature) & Version 2 (60-Obs Time-Series)
# ==============================================================================

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from preprocessing import (
    FEATURE_COLUMNS_V1,
    FEATURE_COLUMNS_V2,
    V2_WARMUP_ROWS,
    clean_electricity_data,
    engineer_features_v2,
    validate_feature_matrix,
)

DEFAULT_MODEL_V1_PATH = os.path.join("model", "isolation_forest_model.pkl")
DEFAULT_MODEL_V2_PATH = os.path.join("model", "anomaly_detector_v2.pkl")


def load_v1_model(model_path: str = DEFAULT_MODEL_V1_PATH) -> Any:
    """Loads the preserved Version 1 (6-feature Isolation Forest) model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Version 1 model file not found at: {model_path}")
    return joblib.load(model_path)


def load_v2_bundle(model_path: str = DEFAULT_MODEL_V2_PATH) -> Dict[str, Any]:
    """Loads the Version 2 time-series anomaly detection bundle."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Version 2 model bundle not found at: {model_path}")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "estimator" not in bundle:
        raise ValueError("Invalid Version 2 model bundle format.")
    return bundle


def build_v1_input_dataframe(
    global_active_power: float,
    hour: int,
    day: int,
    month: int,
    day_of_week: int,
    weekend: int,
) -> pd.DataFrame:
    """
    Constructs and strictly validates a single-row 6-feature DataFrame
    with exact Version 1 column names and order.
    """
    raw = pd.DataFrame(
        {
            "Global_active_power": [global_active_power],
            "Hour": [hour],
            "Day": [day],
            "Month": [month],
            "Day_of_Week": [day_of_week],
            "Weekend": [weekend],
        }
    )
    return validate_feature_matrix(raw, FEATURE_COLUMNS_V1, strict_bounds=True)


def explain_v1_prediction(
    row: Dict[str, Any],
    prediction: int,
    decision_score: float,
    hourly_baseline: Optional[Dict[int, float]] = None,
) -> str:
    """
    Generates a clear, domain-safe explanation for a single-reading V1 prediction.
    Never claims a confirmed electrical fault; describes statistical deviation context.
    """
    power = float(row["Global_active_power"])
    hour = int(row["Hour"])
    weekend = int(row["Weekend"])
    day_label = "weekend" if weekend == 1 else "weekday"

    baseline_note = ""
    if hourly_baseline and hour in hourly_baseline:
        expected_kw = float(hourly_baseline[hour])
        diff = power - expected_kw
        direction = "above" if diff >= 0 else "below"
        baseline_note = (
            f" Historical mean around {hour:02d}:00 is {expected_kw:.2f} kW "
            f"({abs(diff):.2f} kW {direction} baseline)."
        )

    if prediction == -1:
        reasons: List[str] = []
        if 0 <= hour <= 5 and power >= 2.5:
            reasons.append(f"elevated overnight load ({power:.2f} kW at {hour:02d}:00)")
        elif power >= 4.5:
            reasons.append(f"high active power draw ({power:.2f} kW)")
        elif 18 <= hour <= 22 and power <= 0.25:
            reasons.append(f"unusually low draw ({power:.2f} kW) during peak evening hours")
        else:
            reasons.append(
                f"unusual combination of {power:.2f} kW load at {hour:02d}:00 ({day_label})"
            )

        reason_text = "; ".join(reasons)
        return (
            f"Potential Anomaly (Unusual Consumption Pattern): {reason_text}. "
            f"Decision score is {decision_score:.4f} (< 0 indicates short isolation tree path)."
            f"{baseline_note} Treat as an analytical alert, not a confirmed electrical fault."
        )

    return (
        f"Normal Consumption: {power:.2f} kW at {hour:02d}:00 ({day_label}) falls within "
        f"typical historical consumption patterns (decision score {decision_score:.4f} >= 0)."
        f"{baseline_note}"
    )


def predict_single_v1(
    model: Any,
    global_active_power: float,
    hour: int,
    day: int,
    month: int,
    day_of_week: int,
    weekend: int,
    hourly_baseline: Optional[Dict[int, float]] = None,
) -> Dict[str, Any]:
    """
    Validates inputs and performs backward-compatible single-reading inference
    using the Version 1 (6-feature) Isolation Forest model.
    """
    if model is None:
        raise ValueError("Version 1 model must not be None.")

    input_df = build_v1_input_dataframe(
        global_active_power=global_active_power,
        hour=hour,
        day=day,
        month=month,
        day_of_week=day_of_week,
        weekend=weekend,
    )
    pred = int(model.predict(input_df)[0])
    score = float(model.decision_function(input_df)[0])
    status = "Potential Anomaly" if pred == -1 else "Normal"
    explanation = explain_v1_prediction(
        row=input_df.iloc[0].to_dict(),
        prediction=pred,
        decision_score=score,
        hourly_baseline=hourly_baseline,
    )

    return {
        "model_version": "v1",
        "input_df": input_df,
        "prediction": pred,
        "decision_score": score,
        "status": status,
        "explanation": explanation,
    }


def predict_batch_v1(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs validated single-pass batch V1 inference on a DataFrame containing the 6 V1 features.
    Uses `decision_function` once and derives labels (`score < 0 -> -1`) to avoid traversing
    all Isolation Forest trees twice.
    """
    if model is None:
        raise ValueError("Version 1 model must not be None.")
    features_df = validate_feature_matrix(df, FEATURE_COLUMNS_V1, strict_bounds=False)
    out = df.copy()
    scores = model.decision_function(features_df).astype(float)
    preds = np.where(scores < 0.0, -1, 1).astype(int)
    out["Prediction"] = preds
    out["Anomaly_Score"] = scores
    out["Status"] = np.where(preds == -1, "Potential Anomaly", "Normal")
    return out


def predict_historical_v2(
    df: pd.DataFrame,
    v2_bundle: Optional[Dict[str, Any]] = None,
    use_tuned_threshold: bool = False,
) -> pd.DataFrame:
    """
    Runs Version 2 causal time-series anomaly detection on historical data.
    Strictly ensures at least 60 previous observations (`V2_WARMUP_ROWS`) are available
    before scoring any row. The initial 60 warm-up rows are preserved in the returned
    DataFrame with `V2_Available = False` and `V2_Status = 'Warm-up (<60 prior obs)'`.
    """
    if df is None or df.empty:
        raise ValueError("Input historical DataFrame must not be empty.")
    if len(df) <= V2_WARMUP_ROWS:
        raise ValueError(
            f"Version 2 time-series prediction requires more than {V2_WARMUP_ROWS} "
            f"chronological observations (received {len(df)})."
        )

    if v2_bundle is None:
        v2_bundle = load_v2_bundle()

    estimator = v2_bundle["estimator"]
    hourly_profile = v2_bundle.get("hourly_profile")
    expected_features = v2_bundle.get("feature_columns", FEATURE_COLUMNS_V2)
    threshold = (
        float(v2_bundle.get("validation_tuned_threshold", 0.0))
        if use_tuned_threshold
        else float(v2_bundle.get("default_threshold", 0.0))
    )

    # Ensure chronological integrity without losing original index alignment
    work = df.copy()
    if "DateTime" not in work.columns:
        work = clean_electricity_data(work)
    elif not work["DateTime"].is_monotonic_increasing:
        work = work.sort_values("DateTime", kind="mergesort").reset_index(drop=True)

    featured_full = engineer_features_v2(
        work,
        hourly_profile=hourly_profile,
        drop_warmup=False,
    )

    # Identify rows where all 15 causal V2 features (requiring 60 prior obs) are valid
    valid_mask = featured_full[expected_features].notna().all(axis=1)
    # Explicitly guard that the first 60 positional rows are treated as warm-up
    valid_mask.iloc[:V2_WARMUP_ROWS] = False

    if not valid_mask.any():
        raise ValueError("No rows have sufficient 60-observation history for Version 2 scoring.")

    X_v2 = validate_feature_matrix(
        featured_full.loc[valid_mask],
        expected_features=expected_features,
        strict_bounds=False,
    )

    scores_v2 = estimator.decision_function(X_v2).astype(float)
    preds_v2 = np.where(scores_v2 < threshold, -1, 1).astype(int)

    out = work.copy()
    out["V2_Available"] = False
    out.loc[valid_mask.to_numpy(), "V2_Available"] = True
    out["V2_Prediction"] = 0
    out.loc[valid_mask.to_numpy(), "V2_Prediction"] = preds_v2
    out["V2_Anomaly_Score"] = np.nan
    out.loc[valid_mask.to_numpy(), "V2_Anomaly_Score"] = scores_v2
    out["V2_Status"] = "Warm-up (<60 prior obs)"
    out.loc[out["V2_Available"] & (out["V2_Prediction"] == 1), "V2_Status"] = "Normal"
    out.loc[out["V2_Available"] & (out["V2_Prediction"] == -1), "V2_Status"] = "Potential Anomaly"

    # Carry key V2 contextual diagnostics for UI / audit explanations
    for diag_col in ["Rolling_Mean_60m", "Power_Diff_1m", "Deviation_From_Hourly_Mean"]:
        if diag_col in featured_full.columns:
            out[diag_col] = featured_full[diag_col].to_numpy()

    return out


def explain_v2_observation(row: pd.Series) -> str:
    """Formats a concise contextual explanation for a scored V2 observation."""
    if not bool(row.get("V2_Available", False)):
        return "Insufficient historical context (requires 60 prior observations)."

    power = float(row.get("Global_active_power", 0.0))
    score = float(row.get("V2_Anomaly_Score", 0.0))
    pred = int(row.get("V2_Prediction", 1))
    roll60 = row.get("Rolling_Mean_60m")
    diff1 = row.get("Power_Diff_1m")
    hr_dev = row.get("Deviation_From_Hourly_Mean")

    details = []
    if pd.notna(roll60):
        details.append(f"60m baseline={float(roll60):.2f} kW")
    if pd.notna(diff1):
        details.append(f"1m delta={float(diff1):+.2f} kW")
    if pd.notna(hr_dev):
        details.append(f"hourly dev={float(hr_dev):+.2f} kW")
    ctx = ", ".join(details)

    if pred == -1:
        return (
            f"Potential Anomaly (V2 Time-Series): {power:.2f} kW ({ctx}); "
            f"score={score:.4f}. Statistical deviation from recent and hourly patterns."
        )
    return f"Normal (V2 Time-Series): {power:.2f} kW ({ctx}); score={score:.4f}."


if __name__ == "__main__":
    print("Loading saved Version 1 model...")
    v1_model = load_v1_model()
    print("Model loaded successfully.\n")

    samples = [
        {"Global_active_power": 3.6, "Hour": 17, "Day": 16, "Month": 12, "Day_of_Week": 5, "Weekend": 1},
        {"Global_active_power": 5.3, "Hour": 18, "Day": 16, "Month": 12, "Day_of_Week": 5, "Weekend": 1},
        {"Global_active_power": 8.5, "Hour": 23, "Day": 23, "Month": 12, "Day_of_Week": 5, "Weekend": 1},
    ]

    results = []
    for s in samples:
        res = predict_single_v1(
            v1_model,
            global_active_power=s["Global_active_power"],
            hour=s["Hour"],
            day=s["Day"],
            month=s["Month"],
            day_of_week=s["Day_of_Week"],
            weekend=s["Weekend"],
        )
        results.append({
            **s,
            "Prediction": res["prediction"],
            "Decision_Score": round(res["decision_score"], 5),
            "Status": res["status"],
        })
        print(f"- {res['explanation']}")

    print("\n========== PREDICTION RESULTS ==========")
    print(pd.DataFrame(results).to_string(index=False))
