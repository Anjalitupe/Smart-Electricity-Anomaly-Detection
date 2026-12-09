# ==============================================================================
# SMARTENERGY: DATABASE ACCESS LAYER (SQLite)
# Persistent Storage for Users, Consumption Checks, and Audit Activity Logs
# Python Standard Library sqlite3 & hashlib (Zero External Dependencies)
# ==============================================================================

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import secrets
import sqlite3
import tempfile
from datetime import datetime
from typing import Any, Dict, Iterator, Optional

import pandas as pd

# Default Database Path in Project Root
DB_FILENAME = "smartenergy.db"
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), DB_FILENAME)


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Creates and returns a SQLite database connection configured with a 10-second
    busy timeout, foreign-key enforcement, and dict-like row access.
    Resolves DB_PATH dynamically at call time when db_path is None.
    """
    target_db = db_path if db_path is not None else DB_PATH
    conn = sqlite3.connect(target_db, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


@contextlib.contextmanager
def managed_db_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """
    Context manager that opens a SQLite connection, commits on success,
    rolls back on error, and guarantees connection closure on exit.
    """
    conn = get_db_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ------------------------------------------------------------------------------
# 1. Password Hashing & Verification (PBKDF2-HMAC-SHA256)
# ------------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """
    Securely hashes a plaintext password using PBKDF2-HMAC-SHA256 with 100,000 iterations
    and a cryptographically random 16-byte salt.
    Format: pbkdf2:sha256:100000$<salt_hex>$<hash_hex>
    """
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string.")
    salt = secrets.token_hex(16)
    iterations = 100000
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return f"pbkdf2:sha256:{iterations}${salt}${derived_key.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """
    Constant-time password verification against a stored PBKDF2 hash.
    Prevents timing attacks via secrets.compare_digest.
    """
    try:
        if not isinstance(password, str) or not password:
            return False
        if not stored_hash or not stored_hash.startswith("pbkdf2:sha256:"):
            return False
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return False
        header, salt, expected_hash = parts
        iterations = int(header.split(":")[2])
        derived_key = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return secrets.compare_digest(derived_key.hex(), expected_hash)
    except Exception:
        return False


# ------------------------------------------------------------------------------
# 2. Database Schema Initialization & Indexes (Zero Hardcoded Credentials)
# ------------------------------------------------------------------------------

def init_db(db_path: Optional[str] = None) -> None:
    """
    Initializes SQLite database tables and indexes safely.
    Uses CREATE TABLE IF NOT EXISTS to guarantee idempotent execution.
    Repeated calls will NEVER wipe, reset, or overwrite existing data.
    Does NOT automatically seed hardcoded demo credentials.
    """
    with managed_db_connection(db_path) as conn:
        cursor = conn.cursor()

        # Table 1: Users (Hashed passwords, roles, timestamps)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                full_name TEXT,
                role TEXT DEFAULT 'Energy Analyst',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            );
        """)

        # Table 2: Consumption Checks (Exact 6 features, predictions, decision scores)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS consumption_checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT NOT NULL,
                global_active_power REAL NOT NULL,
                hour INTEGER NOT NULL,
                day INTEGER NOT NULL,
                month INTEGER NOT NULL,
                day_of_week INTEGER NOT NULL,
                weekend INTEGER NOT NULL,
                prediction INTEGER NOT NULL,
                anomaly_score REAL,
                status TEXT NOT NULL,
                preset_name TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            );
        """)

        # Table 3: Audit Activity Logs (Security & operational event log; zero secrets)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT,
                event_type TEXT NOT NULL,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            );
        """)

        # Performance & Query Indexes
        index_statements = [
            "CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);",
            "CREATE INDEX IF NOT EXISTS idx_checks_created_at ON consumption_checks(created_at DESC);",
            "CREATE INDEX IF NOT EXISTS idx_checks_username ON consumption_checks(username);",
            "CREATE INDEX IF NOT EXISTS idx_checks_user_id_id ON consumption_checks(user_id, id DESC);",
            "CREATE INDEX IF NOT EXISTS idx_checks_username_id ON consumption_checks(username, id DESC);",
            "CREATE INDEX IF NOT EXISTS idx_checks_prediction ON consumption_checks(prediction);",
            "CREATE INDEX IF NOT EXISTS idx_logs_created_at ON activity_logs(created_at DESC);",
            "CREATE INDEX IF NOT EXISTS idx_logs_username ON activity_logs(username);",
            "CREATE INDEX IF NOT EXISTS idx_logs_event_type ON activity_logs(event_type);",
        ]
        for stmt in index_statements:
            cursor.execute(stmt)


def bootstrap_admin_from_env(db_path: Optional[str] = None) -> bool:
    """
    Optional environment-driven administrator bootstrap for fresh deployments.
    Reads SMARTENERGY_ADMIN_USER and SMARTENERGY_ADMIN_PASSWORD from env vars;
    never embeds hardcoded demo credentials in source code.
    """
    admin_user = os.environ.get("SMARTENERGY_ADMIN_USER", "").strip()
    admin_pass = os.environ.get("SMARTENERGY_ADMIN_PASSWORD", "")
    admin_name = os.environ.get("SMARTENERGY_ADMIN_NAME", "System Administrator").strip()
    if not admin_user or not admin_pass:
        return False
    if get_user_by_username(admin_user, db_path=db_path) is not None:
        return False
    return register_user(
        username=admin_user,
        password=admin_pass,
        full_name=admin_name,
        role="Administrator",
        db_path=db_path,
    )


# ------------------------------------------------------------------------------
# 3. User Authentication & Profile Management
# ------------------------------------------------------------------------------

def verify_user(username: str, password: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Verifies user credentials against the database.
    Returns user dict on success and updates last_login timestamp.
    Logs successful or failed authentication attempts without recording passwords.
    """
    clean_user = username.strip() if isinstance(username, str) else ""
    if not clean_user or not isinstance(password, str) or not password:
        return None

    user_dict: Optional[Dict[str, Any]] = None
    with managed_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, username, password_hash, full_name, role, created_at, last_login
            FROM users
            WHERE username = ?;
        """, (clean_user,))
        row = cursor.fetchone()

        if row and verify_password(password, row["password_hash"]):
            now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute("UPDATE users SET last_login = ? WHERE id = ?;", (now_iso, row["id"]))
            user_dict = {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
                "created_at": row["created_at"],
                "last_login": now_iso,
            }

    if user_dict is not None:
        log_activity(
            "LOGIN_SUCCESS",
            username=user_dict["username"],
            user_id=user_dict["id"],
            details="Successful authentication",
            db_path=db_path,
        )
        return user_dict

    log_activity(
        "LOGIN_FAILURE",
        username=clean_user[:64],
        details="Failed authentication attempt",
        db_path=db_path,
    )
    return None


def get_user_by_username(username: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetches user metadata by username (excluding password_hash)."""
    if not isinstance(username, str) or not username.strip():
        return None
    with managed_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, username, full_name, role, created_at, last_login
            FROM users
            WHERE username = ?;
        """, (username.strip(),))
        row = cursor.fetchone()
        return dict(row) if row else None


def register_user(
    username: str,
    password: str,
    full_name: str = "",
    role: str = "Energy Analyst",
    db_path: Optional[str] = None,
) -> bool:
    """Registers a new user with securely hashed password."""
    clean_user = username.strip() if isinstance(username, str) else ""
    if not clean_user or not isinstance(password, str) or len(password) < 4:
        return False

    hashed = hash_password(password)
    clean_name = full_name.strip() if isinstance(full_name, str) else ""
    clean_role = role.strip() if isinstance(role, str) and role.strip() else "Energy Analyst"

    try:
        with managed_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (username, password_hash, full_name, role)
                VALUES (?, ?, ?, ?);
            """, (clean_user, hashed, clean_name, clean_role))
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        return False

    log_activity(
        "USER_REGISTERED",
        username=clean_user,
        user_id=user_id,
        details=f"New user created with role: {clean_role}",
        db_path=db_path,
    )
    return True


# ------------------------------------------------------------------------------
# 4. Consumption Check Storage & History Retrieval
# ------------------------------------------------------------------------------

def save_consumption_check(
    username: str,
    global_active_power: float,
    hour: int,
    day: int,
    month: int,
    day_of_week: int,
    weekend: int,
    prediction: int,
    anomaly_score: float,
    status: str,
    preset_name: Optional[str] = None,
    user_id: Optional[int] = None,
    db_path: Optional[str] = None,
) -> int:
    """
    Saves an explicitly submitted manual consumption check into SQLite.
    Validates numeric domains and safely resolves user_id if omitted.
    """
    clean_username = username.strip() if isinstance(username, str) else ""
    if not clean_username:
        raise ValueError("Username must be a non-empty string.")

    power_f = float(global_active_power)
    score_f = float(anomaly_score)
    if not (math.isfinite(power_f) and 0.0 <= power_f <= 30.0):
        raise ValueError("global_active_power must be finite and within [0.0, 30.0].")
    if not math.isfinite(score_f):
        raise ValueError("anomaly_score must be finite.")

    hour_i = int(hour)
    day_i = int(day)
    month_i = int(month)
    dow_i = int(day_of_week)
    wknd_i = int(weekend)
    pred_i = int(prediction)

    if not (0 <= hour_i <= 23):
        raise ValueError("hour must be within 0..23.")
    if not (1 <= day_i <= 31):
        raise ValueError("day must be within 1..31.")
    if not (1 <= month_i <= 12):
        raise ValueError("month must be within 1..12.")
    if not (0 <= dow_i <= 6):
        raise ValueError("day_of_week must be within 0..6.")
    if wknd_i not in (0, 1):
        raise ValueError("weekend must be 0 or 1.")
    if pred_i not in (-1, 1):
        raise ValueError("prediction must be -1 or 1.")

    resolved_user_id = user_id
    with managed_db_connection(db_path) as conn:
        cursor = conn.cursor()

        if resolved_user_id is None:
            cursor.execute("SELECT id FROM users WHERE username = ?;", (clean_username,))
            u_row = cursor.fetchone()
            if u_row:
                resolved_user_id = u_row["id"]

        cursor.execute("""
            INSERT INTO consumption_checks (
                user_id, username, global_active_power, hour, day, month,
                day_of_week, weekend, prediction, anomaly_score, status, preset_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (
            resolved_user_id,
            clean_username,
            power_f,
            hour_i,
            day_i,
            month_i,
            dow_i,
            wknd_i,
            pred_i,
            score_f,
            str(status),
            preset_name,
        ))
        check_id = int(cursor.lastrowid)

    log_activity(
        "CONSUMPTION_CHECK",
        username=clean_username,
        user_id=resolved_user_id,
        details=f"Check #{check_id} | Load: {power_f:.2f} kW | Status: {status} | Score: {score_f:.5f}",
        db_path=db_path,
    )
    return check_id


def get_consumption_history(
    limit: int = 50,
    username: Optional[str] = None,
    user_id: Optional[int] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetches the latest consumption checks as a pandas DataFrame for UI rendering.
    Enforces user-specific access control directly at the parameterized SQL query level.
    """
    safe_limit = max(1, min(int(limit), 5000))
    select_cols = """
        SELECT id, created_at AS 'Timestamp', username AS 'Operator',
               global_active_power AS 'Power (kW)', hour AS 'Hour',
               day AS 'Day', month AS 'Month', day_of_week AS 'Day_of_Week',
               weekend AS 'Weekend', status AS 'Status',
               anomaly_score AS 'Decision Score', preset_name AS 'Preset'
        FROM consumption_checks
    """

    with managed_db_connection(db_path) as conn:
        if user_id is not None:
            query = select_cols + " WHERE user_id = ? ORDER BY id DESC LIMIT ?;"
            return pd.read_sql_query(query, conn, params=(int(user_id), safe_limit))
        if username:
            query = select_cols + " WHERE username = ? COLLATE NOCASE ORDER BY id DESC LIMIT ?;"
            return pd.read_sql_query(query, conn, params=(username.strip(), safe_limit))
        query = select_cols + " ORDER BY id DESC LIMIT ?;"
        return pd.read_sql_query(query, conn, params=(safe_limit,))


def is_admin_user(username: str, db_path: Optional[str] = None) -> bool:
    """
    Verifies if a user has the 'Administrator' role directly in the SQLite database.
    Guarantees RBAC is enforced against persistent database state, not mutable UI state.
    """
    if not isinstance(username, str) or not username.strip():
        return False
    user = get_user_by_username(username, db_path=db_path)
    return bool(user and user.get("role") == "Administrator")


def get_total_consumption_checks_count(db_path: Optional[str] = None) -> int:
    """Returns the total number of manual checks logged in SQLite."""
    with managed_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM consumption_checks;")
        return int(cursor.fetchone()[0])


# ------------------------------------------------------------------------------
# 5. Activity Logging & Security Audit Trail
# ------------------------------------------------------------------------------

def log_activity(
    event_type: str,
    username: Optional[str] = None,
    user_id: Optional[int] = None,
    details: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """
    Appends an operational or security event into the audit trail.
    Enforces strict policy: Never log passwords, tokens, or sensitive credentials.
    """
    try:
        with managed_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO activity_logs (user_id, username, event_type, details)
                VALUES (?, ?, ?, ?);
            """, (user_id, username, event_type, details))
    except Exception:
        # Avoid breaking primary application flow if logging encounters a transient lock
        pass


def get_activity_logs(limit: int = 50, db_path: Optional[str] = None) -> pd.DataFrame:
    """Fetches the latest audit events as a pandas DataFrame."""
    safe_limit = max(1, min(int(limit), 5000))
    with managed_db_connection(db_path) as conn:
        query = """
            SELECT id, created_at AS 'Timestamp', username AS 'Operator',
                   event_type AS 'Event Type', details AS 'Details'
            FROM activity_logs
            ORDER BY id DESC
            LIMIT ?;
        """
        return pd.read_sql_query(query, conn, params=(safe_limit,))


def get_database_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Retrieves operational overview counts from the database."""
    target_db = db_path if db_path is not None else DB_PATH
    with managed_db_connection(target_db) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users;")
        total_users = int(cursor.fetchone()[0])

        cursor.execute("SELECT COUNT(*) FROM consumption_checks;")
        total_checks = int(cursor.fetchone()[0])

        cursor.execute("SELECT COUNT(*) FROM activity_logs;")
        total_logs = int(cursor.fetchone()[0])

        cursor.execute("SELECT COUNT(*) FROM consumption_checks WHERE prediction = -1;")
        anomaly_checks = int(cursor.fetchone()[0])

        return {
            "total_users": total_users,
            "total_checks": total_checks,
            "anomaly_checks": anomaly_checks,
            "total_logs": total_logs,
            "db_size_kb": os.path.getsize(target_db) / 1024 if os.path.exists(target_db) else 0.0,
        }


# ------------------------------------------------------------------------------
# Isolated Self-Verification Routine (Uses Temporary Database)
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("SMARTENERGY DATABASE MODULE SELF-TEST (ISOLATED TEMP DB)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_db = os.path.join(tmp_dir, "test_smartenergy.db")
        init_db(temp_db)
        init_db(temp_db)

        test_pass = secrets.token_urlsafe(12)
        assert register_user("self_test_admin", test_pass, "Self Test Admin", "Administrator", db_path=temp_db)
        auth = verify_user("self_test_admin", test_pass, db_path=temp_db)
        assert auth is not None and is_admin_user("self_test_admin", db_path=temp_db)
        assert verify_user("self_test_admin", "wrong_secret", db_path=temp_db) is None

        cid = save_consumption_check(
            username="self_test_admin",
            global_active_power=3.6,
            hour=17,
            day=16,
            month=12,
            day_of_week=5,
            weekend=1,
            prediction=1,
            anomaly_score=0.0821,
            status="Normal",
            preset_name="Self-Test",
            user_id=auth["id"],
            db_path=temp_db,
        )
        assert cid > 0
        assert len(get_consumption_history(limit=5, db_path=temp_db)) == 1
        assert len(get_activity_logs(limit=10, db_path=temp_db)) >= 3

    print("All isolated database module checks passed!")
    print("=" * 60)
