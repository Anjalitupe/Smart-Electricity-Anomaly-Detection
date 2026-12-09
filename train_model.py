# ==============================================================================
# SMART ELECTRICITY CONSUMPTION ANOMALY DETECTION
# Reproducible Training, Status Verification & Evaluation Entry Point
# ==============================================================================
"""
This module serves as the reproducible CLI entry point for checking pipeline status,
training Version 2 time-series anomaly detection models, and running the separate
synthetic anomaly benchmark comparison.

Preservation Policy:
- Version 1 (`model/isolation_forest_model.pkl`, 6 features) is NEVER overwritten.
- Version 2 artifacts are written separately to `model/anomaly_detector_v2.pkl`
  and `model/evaluation_report.json`.
"""

from __future__ import annotations

import argparse
import os
import joblib

from preprocessing import FEATURE_COLUMNS_V1, FEATURE_COLUMNS_V2

MODEL_PATH = os.path.join("model", "isolation_forest_model.pkl")
MODEL_V2_PATH = os.path.join("model", "anomaly_detector_v2.pkl")
EVAL_REPORT_PATH = os.path.join("model", "evaluation_report.json")
DATA_PATH = os.path.join("data", "household_power_consumption.txt")

MODEL_CONFIG = {
    "algorithm": "Isolation Forest",
    "learning_type": "Unsupervised",
    "n_estimators": 100,
    "contamination": 0.05,
    "random_state": 42,
    "features": list(FEATURE_COLUMNS_V1),
}


def check_pipeline_status() -> None:
    """Checks the status of the trained models, evaluation report, and dataset."""
    print("=" * 65)
    print("SMART ELECTRICITY CONSUMPTION ANOMALY DETECTION")
    print("Model Training Status & Reference")
    print("=" * 65)

    print("\n[Version 1 Configuration (Preserved)]")
    print(f"  • Algorithm:       {MODEL_CONFIG['algorithm']}")
    print(f"  • Learning Type:   {MODEL_CONFIG['learning_type']}")
    print(f"  • Estimators:      {MODEL_CONFIG['n_estimators']}")
    print(f"  • Contamination:   {MODEL_CONFIG['contamination']} (5%)")
    print(f"  • Random State:    {MODEL_CONFIG['random_state']}")
    print(f"  • Model Features:  {', '.join(MODEL_CONFIG['features'])}")

    print("\n[Artifact Status]")
    if os.path.exists(DATA_PATH):
        dataset_size_mb = os.path.getsize(DATA_PATH) / (1024 * 1024)
        print(f"  • Dataset found:   {DATA_PATH} ({dataset_size_mb:.2f} MB)")
    else:
        print(f"  • Dataset missing: {DATA_PATH}")

    if os.path.exists(MODEL_PATH):
        model_size_kb = os.path.getsize(MODEL_PATH) / 1024
        print(f"  • V1 Saved Model:  {MODEL_PATH} ({model_size_kb:.2f} KB)")
        try:
            loaded_model = joblib.load(MODEL_PATH)
            print("  • V1 Integrity:    Verified (successfully loaded via joblib)")
            print(f"  • V1 Object:       {type(loaded_model).__name__}")
        except Exception as e:
            print(f"  • V1 Load Error:   {e}")
    else:
        print(f"  • V1 Model missing: {MODEL_PATH}")

    if os.path.exists(MODEL_V2_PATH):
        v2_size_kb = os.path.getsize(MODEL_V2_PATH) / 1024
        print(f"  • V2 Saved Model:  {MODEL_V2_PATH} ({v2_size_kb:.2f} KB)")
        try:
            bundle = joblib.load(MODEL_V2_PATH)
            print(f"  • V2 Model Name:   {bundle.get('model_name')}")
            print(f"  • V2 Features:     {len(bundle.get('feature_columns', FEATURE_COLUMNS_V2))} causal features")
        except Exception as e:
            print(f"  • V2 Load Error:   {e}")
    else:
        print(f"  • V2 Model:        Not yet trained (run `python train_model.py --train-evaluate`)")

    if os.path.exists(EVAL_REPORT_PATH):
        print(f"  • Eval Report:     {EVAL_REPORT_PATH}")

    print("\n[Pipeline Reference]")
    print("  • Preprocessing & feature engineering: `preprocessing.py`")
    print("  • Chronological benchmark & tuning:    `evaluation.py`")
    print("  • Run `python train_model.py --train-evaluate` to train & benchmark V2.")
    print("=" * 65)


def run_training_and_evaluation(nrows: int = 100000) -> dict:
    """Runs chronological V2 training, validation tuning, and synthetic test benchmarking."""
    from evaluation import run_benchmark_and_model_comparison

    print("=" * 75)
    print("RUNNING CHRONOLOGICAL V2 TRAINING & SYNTHETIC BENCHMARK EVALUATION")
    print("=" * 75)
    report = run_benchmark_and_model_comparison(
        data_path=DATA_PATH,
        model_v1_path=MODEL_PATH,
        save_v2_model_path=MODEL_V2_PATH,
        save_report_path=EVAL_REPORT_PATH,
        nrows=nrows,
        random_state=42,
    )

    splits = report["chronological_splits"]
    print(f"\n[Chronological Splits] Train={splits['train_v2_rows']:,} | Val={splits['val_eval_rows']:,} | Test={splits['test_eval_rows']:,}")
    print("\n[Untouched Test Benchmark Comparison (Default Threshold = 0.0)]")
    header = f"{'Model':<48} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'AUC':>6} | {'FPR':>6} | {'FNR':>6} | {'Inf(s)':>6}"
    print(header)
    print("-" * len(header))
    for m in report["model_comparison"]:
        t = m["test_default"]
        auc_str = f"{t['roc_auc']:.4f}" if t["roc_auc"] is not None else "  N/A "
        print(
            f"{m['model_name']:<48} | {t['precision']:>6.4f} | {t['recall']:>6.4f} | "
            f"{t['f1_score']:>6.4f} | {auc_str:>6} | {t['fpr']:>6.4f} | {t['fnr']:>6.4f} | {t['inference_time_sec']:>6.3f}"
        )

    sel = report["selected_v2_model"]
    print(f"\n[Selected V2 Model] {sel['model_name']}")
    print(f"  • Saved to: {sel['artifact_path']} (V1 preserved unmodified at {MODEL_PATH})")
    print(f"  • Report:   {EVAL_REPORT_PATH}")
    print("=" * 75)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartEnergy Model Training & Evaluation CLI")
    parser.add_argument(
        "--train-evaluate",
        action="store_true",
        help="Train V2 models on chronological train split, tune on validation, and evaluate on untouched test benchmark.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=100000,
        help="Number of raw rows to load from UCI dataset (default: 100000).",
    )
    args = parser.parse_args()

    if args.train_evaluate:
        run_training_and_evaluation(nrows=args.nrows)
    else:
        check_pipeline_status()


if __name__ == "__main__":
    main()
