# ==============================================================================
# SMARTENERGY: DATA PREPROCESSING & VERSIONED FEATURE ENGINEERING PIPELINE
# Supports Version 1 (6-Feature Point Interface) & Version 2 (Causal Time-Series)
# ==============================================================================

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = os.path.join("data", "household_power_consumption.txt")
DEFAULT_MODEL_V1_PATH = os.path.join("model", "isolation_forest_model.pkl")

NUMERIC_RAW_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

# Version 1: Preserved exact 6-feature schema expected by model/isolation_forest_model.pkl
FEATURE_COLUMNS_V1: List[str] = [
    "Global_active_power",
    "Hour",
    "Day",
    "Month",
    "Day_of_Week",
    "Weekend",
]

# Version 2: Causal time-series & contextual feature schema (zero future leakage)
FEATURE_COLUMNS_V2: List[str] = [
    "Global_active_power",
    "Hour",
    "Day_of_Week",
    "Weekend",
    "Hour_Sin",
    "Hour_Cos",
    "Power_Lag_1",
    "Power_Lag_5",
    "Power_Lag_60",
    "Rolling_Mean_15m",
    "Rolling_Std_15m",
    "Rolling_Mean_60m",
    "Power_Diff_1m",
    "Deviation_From_Rolling_60m",
    "Deviation_From_Hourly_Mean",
]

V2_WARMUP_ROWS = 60


def load_raw_electricity_data(
    filepath: str = DEFAULT_DATA_PATH,
    nrows: Optional[int] = 100000,
    usecols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Loads raw household electricity consumption observations from semicolon-delimited text.
    Converts '?' markers directly to NaN without modifying source files.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")

    read_kwargs: Dict[str, Any] = {
        "sep": ";",
        "na_values": "?",
        "low_memory": False,
    }
    if nrows is not None:
        read_kwargs["nrows"] = nrows
    if usecols is not None:
        read_kwargs["usecols"] = usecols

    return pd.read_csv(filepath, **read_kwargs)


def clean_electricity_data(
    df: pd.DataFrame,
    require_all_numeric: bool = False,
    return_report: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Cleans raw electricity data with strict type, range, duplicate, and chronological validation:
    1. Coerces numeric columns to float.
    2. Drops rows with missing Global_active_power (or all numeric columns if requested).
    3. Drops physically invalid negative power values.
    4. Parses Date + Time into DateTime (dayfirst=True) and drops unparseable rows.
    5. Removes duplicate timestamps and sorts strictly chronologically.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty or None.")

    cleaned = df.copy()
    raw_rows = len(cleaned)

    # Coerce numeric columns present in DataFrame
    present_numeric = [col for col in NUMERIC_RAW_COLUMNS if col in cleaned.columns]
    if "Global_active_power" not in present_numeric:
        raise ValueError("Required column 'Global_active_power' missing from input DataFrame.")

    for col in present_numeric:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Handle missing values
    subset_cols = present_numeric if require_all_numeric else ["Global_active_power"]
    before_na = len(cleaned)
    cleaned = cleaned.dropna(subset=subset_cols)
    missing_dropped = before_na - len(cleaned)

    # Validate non-negative active power
    before_neg = len(cleaned)
    cleaned = cleaned[cleaned["Global_active_power"] >= 0.0]
    invalid_power_dropped = before_neg - len(cleaned)

    # Parse and validate DateTime
    if "DateTime" not in cleaned.columns:
        if "Date" not in cleaned.columns or "Time" not in cleaned.columns:
            raise ValueError("Input DataFrame must contain 'Date' and 'Time' or 'DateTime'.")
        dt_strings = cleaned["Date"].astype(str).str.strip() + " " + cleaned["Time"].astype(str).str.strip()
        cleaned["DateTime"] = pd.to_datetime(
            dt_strings,
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce",
        )
        # Fallback for non-standard date formats if strict format produced NaTs
        nat_mask = cleaned["DateTime"].isna()
        if nat_mask.any():
            cleaned.loc[nat_mask, "DateTime"] = pd.to_datetime(
                dt_strings[nat_mask],
                dayfirst=True,
                errors="coerce",
            )
    else:
        cleaned["DateTime"] = pd.to_datetime(cleaned["DateTime"], errors="coerce")

    before_dt = len(cleaned)
    cleaned = cleaned.dropna(subset=["DateTime"])
    invalid_dt_dropped = before_dt - len(cleaned)

    # Remove duplicate timestamps & enforce chronological order
    before_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["DateTime"], keep="first")
    duplicates_dropped = before_dup - len(cleaned)

    cleaned = cleaned.sort_values("DateTime", kind="mergesort").reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "missing_dropped": int(missing_dropped),
        "invalid_power_dropped": int(invalid_power_dropped),
        "invalid_dt_dropped": int(invalid_dt_dropped),
        "duplicates_dropped": int(duplicates_dropped),
        "clean_rows": int(len(cleaned)),
        "start_datetime": str(cleaned["DateTime"].iloc[0]) if len(cleaned) else None,
        "end_datetime": str(cleaned["DateTime"].iloc[-1]) if len(cleaned) else None,
        "is_monotonic_increasing": bool(cleaned["DateTime"].is_monotonic_increasing),
    }

    if return_report:
        return cleaned, report
    return cleaned


def engineer_features_v1(df: pd.DataFrame) -> pd.DataFrame:
    """
    Version 1 Feature Pipeline (Preserved 6-Feature Schema):
    Extracts [Global_active_power, Hour, Day, Month, Day_of_Week, Weekend]
    using fast vectorized operations while matching legacy training definitions.
    """
    if "DateTime" not in df.columns:
        raise ValueError("DataFrame must contain 'DateTime' column before V1 feature engineering.")

    out = df.copy()
    dt = pd.to_datetime(out["DateTime"])
    out["Hour"] = dt.dt.hour.astype(int)
    out["Day"] = dt.dt.day.astype(int)
    out["Month"] = dt.dt.month.astype(int)
    out["Day_of_Week"] = dt.dt.dayofweek.astype(int)
    out["Weekend"] = (out["Day_of_Week"] >= 5).astype(int)
    return out


def fit_hourly_baseline(train_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Fits hourly mean active power baseline strictly on training data to prevent
    any validation/test leakage when computing Deviation_From_Hourly_Mean.
    """
    if "Hour" not in train_df.columns:
        train_df = engineer_features_v1(train_df)

    hourly_means = train_df.groupby("Hour")["Global_active_power"].mean().to_dict()
    global_mean = float(train_df["Global_active_power"].mean())
    return {
        "hourly_means": {int(k): float(v) for k, v in hourly_means.items()},
        "global_mean": global_mean,
    }


def engineer_features_v2(
    df: pd.DataFrame,
    hourly_profile: Optional[Dict[str, Any]] = None,
    drop_warmup: bool = True,
) -> pd.DataFrame:
    """
    Version 2 Feature Pipeline (Leak-Free Causal Time-Series Features):
    Requires chronologically ordered DataFrame. All lag and rolling calculations
    use `.shift(1)` or positive lags so observation `t` NEVER sees future values
    or includes itself in its own rolling baseline.
    """
    if "DateTime" not in df.columns:
        raise ValueError("DataFrame must contain 'DateTime' column before V2 feature engineering.")
    if not df["DateTime"].is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted chronologically before V2 feature engineering.")

    out = engineer_features_v1(df)

    # Cyclical hour encoding for distance/margin-based models (LOF, One-Class SVM)
    angle = 2.0 * np.pi * out["Hour"] / 24.0
    out["Hour_Sin"] = np.sin(angle)
    out["Hour_Cos"] = np.cos(angle)

    power = out["Global_active_power"].astype(float)

    # Strictly causal lag features (past observations only)
    out["Power_Lag_1"] = power.shift(1)
    out["Power_Lag_5"] = power.shift(5)
    out["Power_Lag_60"] = power.shift(60)

    # Strictly causal rolling baselines (shift(1) excludes current observation t)
    past_power = power.shift(1)
    out["Rolling_Mean_15m"] = past_power.rolling(window=15, min_periods=5).mean()
    out["Rolling_Std_15m"] = past_power.rolling(window=15, min_periods=5).std().fillna(0.0)
    out["Rolling_Mean_60m"] = past_power.rolling(window=60, min_periods=15).mean()

    # Instantaneous change & short-term baseline deviation
    out["Power_Diff_1m"] = power - out["Power_Lag_1"]
    out["Deviation_From_Rolling_60m"] = power - out["Rolling_Mean_60m"]

    # Train-fitted hourly baseline deviation (fallback to causal expanding hourly mean if omitted)
    if hourly_profile is not None:
        hourly_map = hourly_profile["hourly_means"]
        fallback = float(hourly_profile["global_mean"])
        expected_hourly = out["Hour"].map(hourly_map).fillna(fallback)
    else:
        expected_hourly = (
            out.groupby("Hour")["Global_active_power"]
            .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
            .fillna(power.expanding(min_periods=1).mean())
        )
    out["Deviation_From_Hourly_Mean"] = power - expected_hourly

    if drop_warmup:
        out = out.dropna(subset=FEATURE_COLUMNS_V2).reset_index(drop=True)

    return out


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits time-ordered observations chronologically into non-overlapping
    train, validation, and test DataFrames.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    if not df["DateTime"].is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted chronologically before splitting.")

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    # Assert zero chronological overlap
    assert train_df["DateTime"].max() < val_df["DateTime"].min(), "Train/Val chronological overlap!"
    assert val_df["DateTime"].max() < test_df["DateTime"].min(), "Val/Test chronological overlap!"

    return train_df, val_df, test_df


def validate_feature_matrix(
    df: pd.DataFrame,
    expected_features: List[str] = FEATURE_COLUMNS_V1,
    strict_bounds: bool = True,
) -> pd.DataFrame:
    """
    Validates that a DataFrame has exact expected feature names, ordering, numeric types,
    finite values, and valid domain ranges before model inference or training.
    Returns a clean DataFrame with columns ordered identically to `expected_features`.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Feature input must be a non-empty pandas DataFrame.")

    missing = [col for col in expected_features if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    aligned = df[expected_features].copy()

    for col in expected_features:
        aligned[col] = pd.to_numeric(aligned[col], errors="raise")

    if aligned.isna().any().any():
        raise ValueError("Feature matrix contains NaN values.")

    if not np.isfinite(aligned.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains infinite values.")

    if strict_bounds:
        if (aligned["Global_active_power"] < 0).any() or (aligned["Global_active_power"] > 30).any():
            raise ValueError("Global_active_power must be between 0.0 and 30.0 kW.")
        if "Hour" in aligned and ((aligned["Hour"] < 0).any() or (aligned["Hour"] > 23).any()):
            raise ValueError("Hour must be between 0 and 23.")
        if "Day" in aligned and ((aligned["Day"] < 1).any() or (aligned["Day"] > 31).any()):
            raise ValueError("Day must be between 1 and 31.")
        if "Month" in aligned and ((aligned["Month"] < 1).any() or (aligned["Month"] > 12).any()):
            raise ValueError("Month must be between 1 and 12.")
        if "Day_of_Week" in aligned and ((aligned["Day_of_Week"] < 0).any() or (aligned["Day_of_Week"] > 6).any()):
            raise ValueError("Day_of_Week must be between 0 and 6.")
        if "Weekend" in aligned and not aligned["Weekend"].isin([0, 1]).all():
            raise ValueError("Weekend must be binary (0 or 1).")

    return aligned


def load_and_prepare_v1(
    filepath: str = DEFAULT_DATA_PATH,
    nrows: Optional[int] = 100000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fast, reusable Version 1 pipeline loader for dashboard and verification scripts.
    Reads only required columns (`Date`, `Time`, `Global_active_power`), cleans data,
    and generates the exact 6 V1 features.
    """
    raw_df = load_raw_electricity_data(
        filepath=filepath,
        nrows=nrows,
        usecols=["Date", "Time", "Global_active_power"],
    )
    cleaned_df, report = clean_electricity_data(raw_df, return_report=True)
    featured_df = engineer_features_v1(cleaned_df)
    return featured_df, report


if __name__ == "__main__":
    print("=" * 65)
    print("SMARTENERGY PREPROCESSING MODULE VERIFICATION")
    print("=" * 65)
    df_v1, quality = load_and_prepare_v1()
    print("\n[Data Quality Report]")
    for k, v in quality.items():
        print(f"  • {k}: {v}")

    train_df, val_df, test_df = chronological_split(df_v1)
    profile = fit_hourly_baseline(train_df)
    train_v2 = engineer_features_v2(train_df, hourly_profile=profile)
    val_v2 = engineer_features_v2(val_df, hourly_profile=profile)
    test_v2 = engineer_features_v2(test_df, hourly_profile=profile)

    print("\n[Chronological Splits & Feature Shapes]")
    print(f"  • V1 Features ({len(FEATURE_COLUMNS_V1)}): {FEATURE_COLUMNS_V1}")
    print(f"  • V2 Features ({len(FEATURE_COLUMNS_V2)}): {len(FEATURE_COLUMNS_V2)} leak-free features")
    print(f"  • Train V2 shape: {train_v2[FEATURE_COLUMNS_V2].shape}")
    print(f"  • Val   V2 shape: {val_v2[FEATURE_COLUMNS_V2].shape}")
    print(f"  • Test  V2 shape: {test_v2[FEATURE_COLUMNS_V2].shape}")
    print("=" * 65)
