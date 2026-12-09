# ==============================================================================
# INTEGRATION & VERIFICATION TEST SUITE
# Verifies Isolated SQLite Auth/RBAC, Preprocessing, V1/V2 Prediction, & Integrity
# ==============================================================================

import io
import os
import sqlite3
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import database as db
import evaluation as eval_fw
import prediction as pred_engine
import preprocessing as prep

TEST_PASS_COUNT = 0
TEST_FAIL_COUNT = 0


def record_result(test_name: str, passed: bool, message: str = ""):
    global TEST_PASS_COUNT, TEST_FAIL_COUNT
    if passed:
        TEST_PASS_COUNT += 1
        print(f"  [PASS] {test_name} {message}")
    else:
        TEST_FAIL_COUNT += 1
        print(f"  [FAIL] {test_name}: {message}")


def test_suite():
    print("=" * 72)
    print("RUNNING SMARTENERGY INTEGRATION & SECURITY VERIFICATION SUITE")
    print("=" * 72)

    prod_db_path = db.DB_PATH

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_db = os.path.join(tmp_dir, "isolated_test.db")

        # ----------------------------------------------------------------------
        # 1. Isolated Database Initialization, Idempotency & Indexes
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 1: Isolated DB Init, Indexes & Connection Closure ---")
        try:
            db.init_db(temp_db)
            record_result("Isolated db.init_db()", os.path.exists(temp_db), f"Created at {temp_db}")

            # Verify zero hardcoded demo credentials are auto-seeded into fresh DB
            with db.managed_db_connection(temp_db) as conn:
                user_count_1 = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
                indexes = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index';"
                    ).fetchall()
                }
            record_result(
                "No Hardcoded Demo Users Auto-Seeded",
                user_count_1 == 0,
                f"Fresh DB user count = {user_count_1}",
            )

            expected_indexes = {
                "idx_users_username",
                "idx_checks_created_at",
                "idx_checks_username",
                "idx_checks_user_id_id",
                "idx_checks_username_id",
                "idx_checks_prediction",
                "idx_logs_created_at",
                "idx_logs_username",
                "idx_logs_event_type",
            }
            record_result(
                "Required Performance Indexes Created",
                expected_indexes.issubset(indexes),
                f"Verified {len(expected_indexes)} indexes",
            )

            # Call init_db again to verify idempotency
            db.init_db(temp_db)
            with db.managed_db_connection(temp_db) as conn:
                user_count_2 = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
            record_result(
                "Repeated db.init_db() Idempotency",
                user_count_1 == user_count_2,
                f"User count preserved ({user_count_1} == {user_count_2})",
            )
        except Exception as e:
            record_result("Isolated DB Init", False, str(e))

        # ----------------------------------------------------------------------
        # 2. Authentication, Password Hashing & RBAC Isolation
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 2: Authentication, PBKDF2 Hashing & RBAC ---")
        try:
            reg_admin = db.register_user(
                "iso_admin", "StrongAdmin!99", "Isolated Admin", "Administrator", db_path=temp_db
            )
            reg_op = db.register_user(
                "iso_operator", "StrongOp!88", "Isolated Operator", "Operations Lead", db_path=temp_db
            )
            dup_admin = db.register_user(
                "iso_admin", "AnotherPass!1", "Duplicate", "Administrator", db_path=temp_db
            )
            record_result("Register Admin & Operator in Temp DB", reg_admin and reg_op, "2 users created")
            record_result("Reject Duplicate Username Registration", not dup_admin, "IntegrityError handled")

            admin_auth = db.verify_user("iso_admin", "StrongAdmin!99", db_path=temp_db)
            op_auth = db.verify_user("iso_operator", "StrongOp!88", db_path=temp_db)
            bad_pass = db.verify_user("iso_admin", "wrong_pass", db_path=temp_db)
            ghost_user = db.verify_user("ghost_user", "StrongAdmin!99", db_path=temp_db)

            record_result("Admin Auth Success", admin_auth is not None and admin_auth["role"] == "Administrator")
            record_result("Operator Auth Success", op_auth is not None and op_auth["role"] == "Operations Lead")
            record_result("Invalid Password Rejected", bad_pass is None)
            record_result("Non-existent User Rejected", ghost_user is None)
            record_result(
                "RBAC is_admin_user() Check",
                db.is_admin_user("iso_admin", db_path=temp_db)
                and not db.is_admin_user("iso_operator", db_path=temp_db),
                "Admin=True, Operator=False",
            )

            with db.managed_db_connection(temp_db) as conn:
                hashes = [r[0] for r in conn.execute("SELECT password_hash FROM users;").fetchall()]
            all_pbkdf2 = len(hashes) == 2 and all(h.startswith("pbkdf2:sha256:") for h in hashes)
            record_result("All Password Hashes Are PBKDF2", all_pbkdf2)

            # Env-var bootstrap check in a fresh DB
            env_db = os.path.join(tmp_dir, "env_bootstrap.db")
            db.init_db(env_db)
            prev_u = os.environ.get("SMARTENERGY_ADMIN_USER")
            prev_p = os.environ.get("SMARTENERGY_ADMIN_PASSWORD")
            try:
                os.environ["SMARTENERGY_ADMIN_USER"] = "env_admin"
                os.environ["SMARTENERGY_ADMIN_PASSWORD"] = "EnvStrongPass!42"
                boot_ok = db.bootstrap_admin_from_env(env_db)
                boot_auth = db.verify_user("env_admin", "EnvStrongPass!42", db_path=env_db)
                record_result(
                    "Env-Var Admin Bootstrap (Isolated DB)",
                    boot_ok and boot_auth is not None and boot_auth["role"] == "Administrator",
                )
            finally:
                if prev_u is None:
                    os.environ.pop("SMARTENERGY_ADMIN_USER", None)
                else:
                    os.environ["SMARTENERGY_ADMIN_USER"] = prev_u
                if prev_p is None:
                    os.environ.pop("SMARTENERGY_ADMIN_PASSWORD", None)
                else:
                    os.environ["SMARTENERGY_ADMIN_PASSWORD"] = prev_p
        except Exception as e:
            record_result("Authentication & RBAC", False, str(e))

        # ----------------------------------------------------------------------
        # 3. Consumption Check Storage, Input Validation & History Scoping
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 3: Consumption Checks, Scoping & Audit Logs ---")
        try:
            c1 = db.save_consumption_check(
                username="iso_admin",
                global_active_power=1.6,
                hour=14,
                day=15,
                month=6,
                day_of_week=2,
                weekend=0,
                prediction=1,
                anomaly_score=0.1042,
                status="Normal",
                preset_name="Standard Daytime",
                db_path=temp_db,
            )
            c2 = db.save_consumption_check(
                username="iso_operator",
                global_active_power=8.5,
                hour=3,
                day=23,
                month=12,
                day_of_week=1,
                weekend=0,
                prediction=-1,
                anomaly_score=-0.1458,
                status="Potential Anomaly",
                preset_name="Extreme Nocturnal Spike",
                db_path=temp_db,
            )
            record_result("Save Checks for Admin & Operator", c1 > 0 and c2 > 0, f"IDs {c1}, {c2}")

            invalid_rejected = False
            try:
                db.save_consumption_check(
                    username="iso_operator",
                    global_active_power=-2.0,
                    hour=10,
                    day=1,
                    month=1,
                    day_of_week=0,
                    weekend=0,
                    prediction=1,
                    anomaly_score=0.1,
                    status="Normal",
                    db_path=temp_db,
                )
            except ValueError:
                invalid_rejected = True
            record_result("DB Rejects Invalid Negative Power", invalid_rejected)

            op_history = db.get_consumption_history(limit=25, username="iso_operator", db_path=temp_db)
            all_history = db.get_consumption_history(limit=25, db_path=temp_db)
            record_result(
                "User-Specific History Isolation",
                len(op_history) == 1 and op_history.iloc[0]["Operator"] == "iso_operator",
                f"Operator rows={len(op_history)}",
            )
            record_result(
                "System-Wide History Retrieval (Admin Scope)",
                len(all_history) == 2,
                f"Total rows={len(all_history)}",
            )

            expected_cols = {
                "Timestamp", "Operator", "Power (kW)", "Hour", "Day", "Month",
                "Day_of_Week", "Weekend", "Status", "Decision Score", "Preset"
            }
            record_result("History Column Integrity", expected_cols.issubset(set(all_history.columns)))

            logs_df = db.get_activity_logs(limit=20, db_path=temp_db)
            secrets_clean = not any(
                kw in f"{r.get('Details', '')} {r.get('Operator', '')}"
                for _, r in logs_df.iterrows()
                for kw in ["StrongAdmin!99", "StrongOp!88", "password_hash"]
            )
            record_result("Audit Logs Free of Secrets", not logs_df.empty and secrets_clean)
        except Exception as e:
            record_result("Checks & Audit Logs", False, str(e))

        # ----------------------------------------------------------------------
        # 4. Production Database Read-Only Preservation Check
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 4: Production SQLite Read-Only Integrity ---")
        try:
            if os.path.exists(prod_db_path):
                ro_conn = sqlite3.connect(f"file:{prod_db_path}?mode=ro", uri=True)
                try:
                    users = {r[0] for r in ro_conn.execute("SELECT username FROM users;").fetchall()}
                    checks_cnt = ro_conn.execute("SELECT COUNT(*) FROM consumption_checks;").fetchone()[0]
                    logs_cnt = ro_conn.execute("SELECT COUNT(*) FROM activity_logs;").fetchone()[0]
                finally:
                    ro_conn.close()
                record_result(
                    "Production DB Existing Accounts Preserved",
                    {"admin", "operator", "analyst"}.issubset(users),
                    f"Users={len(users)}, Checks={checks_cnt}, Logs={logs_cnt}",
                )
            else:
                record_result("Production DB Present", False, f"Missing {prod_db_path}")
        except Exception as e:
            record_result("Production DB Read-Only Check", False, str(e))

        # ----------------------------------------------------------------------
        # 5. Preprocessing & Input Validation Tests
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 5: Preprocessing & Validation ---")
        try:
            synthetic_raw = pd.DataFrame({
                "Date": ["16/12/2006", "16/12/2006", "16/12/2006", "16/12/2006", "16/12/2006"],
                "Time": ["17:26:00", "17:24:00", "17:24:00", "17:25:00", "17:27:00"],
                "Global_active_power": ["1.8", "1.5", "1.5", "?", "-3.0"],
            })
            cleaned, q_rep = prep.clean_electricity_data(synthetic_raw, return_report=True)
            record_result(
                "Clean Handles Missing/Negative/Dup/Sorting",
                len(cleaned) == 2 and q_rep["missing_dropped"] == 1 and q_rep["invalid_power_dropped"] == 1
                and q_rep["duplicates_dropped"] == 1 and q_rep["is_monotonic_increasing"],
                f"Clean rows={len(cleaned)}, Report={q_rep}",
            )
        except Exception as e:
            record_result("Preprocessing Cleaning", False, str(e))

        # ----------------------------------------------------------------------
        # 6. ML Models (V1 & V2), Explanations & Evaluation Metrics
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 6: V1/V2 Model Prediction, Validation & Metrics ---")
        try:
            model_v1 = pred_engine.load_v1_model()
            record_result("V1 Model Loadable & Params Intact",
                          getattr(model_v1, "n_estimators", None) == 100
                          and getattr(model_v1, "contamination", None) == 0.05
                          and getattr(model_v1, "random_state", None) == 42)

            # Backward-compatible 6-feature inferences
            sample_inputs = [
                (3.6, 17, 16, 12, 5, 1, 1),
                (5.3, 18, 16, 12, 5, 1, -1),
                (8.5, 23, 23, 12, 5, 1, -1),
            ]
            preds_ok = True
            for pwr, hr, dy, mo, dow, wk, exp in sample_inputs:
                res = pred_engine.predict_single_v1(model_v1, pwr, hr, dy, mo, dow, wk)
                expl_lower = res["explanation"].lower()
                if res["prediction"] != exp:
                    preds_ok = False
                if exp == -1 and ("potential anomaly" not in expl_lower or "not a confirmed electrical fault" not in expl_lower):
                    preds_ok = False
            record_result("V1 Baseline Predictions & Explanations", preds_ok, "Outputs [1, -1, -1]")

            # Reject invalid manual inputs (edge cases: invalid hour, NaN, Weekend=2, Day=0, negative power)
            edge_cases = [
                ("Hour=25", (2.0, 25, 15, 6, 2, 0)),
                ("NaN Power", (float("nan"), 12, 15, 6, 2, 0)),
                ("Weekend=2", (2.0, 12, 15, 6, 2, 2)),
                ("Day=0", (2.0, 12, 0, 6, 2, 0)),
                ("Negative Power", (-0.5, 12, 15, 6, 2, 0)),
            ]
            all_rejected = True
            for label, args in edge_cases:
                try:
                    pred_engine.predict_single_v1(model_v1, *args)
                    all_rejected = False
                    break
                except ValueError:
                    pass
            record_result("V1 Rejects Invalid Edge-Case Inputs (5/5)", all_rejected)

            # V2 bundle and 60-observation guard
            v2_bundle = pred_engine.load_v2_bundle()
            small_df = pd.DataFrame({
                "DateTime": pd.date_range("2007-01-01", periods=30, freq="1min"),
                "Global_active_power": np.full(30, 1.5),
            })
            v2_guard_ok = False
            try:
                pred_engine.predict_historical_v2(small_df, v2_bundle=v2_bundle)
            except ValueError:
                v2_guard_ok = True
            record_result("V2 Enforces >60 Prior Observations Guard", v2_guard_ok)

            # Evaluation metrics sanity check
            m = eval_fw.compute_classification_metrics(
                y_true=np.array([0, 0, 1, 1]),
                y_pred_binary=np.array([0, 1, 1, 0]),
                anomaly_scores=np.array([0.1, 0.8, 0.9, 0.2]),
            )
            record_result(
                "Evaluation Metrics Calculation",
                m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5 and m["fnr"] == 0.5,
                f"P={m['precision']}, R={m['recall']}, F1={m['f1_score']}",
            )
        except Exception as e:
            record_result("V1/V2 Prediction & Evaluation", False, str(e))

        # ----------------------------------------------------------------------
        # 7. Streamlit App Cache Loaders (Pointed to Isolated Temp DB)
        # ----------------------------------------------------------------------
        print("\n--- TEST GROUP 7: Application Cache Loaders (Isolated DB) ---")
        original_db_path = db.DB_PATH
        try:
            db.DB_PATH = temp_db
            import app

            loaded_v1 = app.load_trained_model()
            record_result("app.load_trained_model()", loaded_v1 is not None)

            data = app.load_and_preprocess_dataset()
            req_v1 = {"Global_active_power", "Hour", "Day", "Month", "Day_of_Week",
                      "Weekend", "Prediction", "Anomaly_Score", "Status"}
            record_result(
                "app.load_and_preprocess_dataset() V1",
                data is not None and len(data) == 99992 and req_v1.issubset(set(data.columns)),
                f"Loaded {len(data):,} V1 rows",
            )

            data_v2 = app.load_v2_historical_dataset()
            req_v2 = {"V2_Available", "V2_Prediction", "V2_Anomaly_Score", "V2_Status"}
            v2_warmup_ok = (data_v2.iloc[:60]["V2_Available"] == False).all() and (data_v2.iloc[60:]["V2_Available"] == True).all()
            record_result(
                "app.load_v2_historical_dataset() Lazy V2",
                data_v2 is not None and len(data_v2) == 99992
                and req_v2.issubset(set(data_v2.columns))
                and v2_warmup_ok,
                f"Verified lazy V2 with 60-obs warm-up guard",
            )

            eval_rep = app.load_evaluation_report()
            record_result(
                "app.load_evaluation_report()",
                isinstance(eval_rep, dict) and "model_comparison" in eval_rep,
                "Evaluation JSON loaded for ML Model tab",
            )

            # CSV export tests (anomaly surveillance + empty DataFrame + history export)
            sample_anom = pd.DataFrame({
                "Date": ["2006-12-16"],
                "Time": ["18:00:00"],
                "Global_active_power": [5.34567],
                "Hour": [18],
                "Day_of_Week": [5],
                "Weekend": [1],
                "Active_Score": [-0.02950123],
                "Severity_Tier": ["High Deviation (Tier 1)"],
                "Active_Status": ["Potential Anomaly"],
            })
            anom_bytes = app.prepare_anomaly_csv_export(sample_anom)
            anom_csv = pd.read_csv(io.BytesIO(anom_bytes))
            expected_csv_cols = [
                "Date", "Time", "Active Power (kW)", "Hour", "Day_of_Week",
                "Weekend", "Anomaly_Score", "Severity_Tier", "Status",
            ]
            empty_bytes = app.prepare_anomaly_csv_export(sample_anom.iloc[0:0])
            empty_csv = pd.read_csv(io.BytesIO(empty_bytes))
            record_result(
                "Anomaly CSV Export (Columns, Formatting & Empty Edge Case)",
                list(anom_csv.columns) == expected_csv_cols
                and len(anom_csv) == 1
                and abs(float(anom_csv.iloc[0]["Active Power (kW)"]) - 5.3457) < 1e-4
                and list(empty_csv.columns) == expected_csv_cols
                and len(empty_csv) == 0,
                f"{len(anom_bytes)} bytes non-empty, {len(empty_bytes)} bytes empty",
            )

            hist_sample = db.get_consumption_history(limit=5, db_path=temp_db)
            hist_bytes = app.prepare_history_csv_export(hist_sample)
            hist_csv = pd.read_csv(io.BytesIO(hist_bytes))
            empty_hist_bytes = app.prepare_history_csv_export(hist_sample.iloc[0:0])
            empty_hist_csv = pd.read_csv(io.BytesIO(empty_hist_bytes))
            record_result(
                "Check History CSV Export (Non-Empty & Empty)",
                len(hist_csv) == len(hist_sample) and len(empty_hist_csv) == 0 and "Decision Score" in empty_hist_csv.columns,
                f"Exported {len(hist_csv)} history rows",
            )
        except Exception as e:
            record_result("App Dataset Loaders", False, str(e))
        finally:
            db.DB_PATH = original_db_path

    # Summary
    print("\n" + "=" * 72)
    print(f"VERIFICATION SUMMARY: {TEST_PASS_COUNT} PASSED, {TEST_FAIL_COUNT} FAILED")
    print("=" * 72)
    return 0 if TEST_FAIL_COUNT == 0 else 1


if __name__ == "__main__":
    sys.exit(test_suite())
