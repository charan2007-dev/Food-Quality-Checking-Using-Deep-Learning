"""
SQLite Database Layer (database.py)
-----------------------------------
Stores inspection history, user feedback & verified corrections, model versions
for backup/rollback, and continuous-learning retraining run logs.
Includes safe schema migrations that preserve all existing records.
"""

import os
import json
import sqlite3
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "food_inspection.db")

VALID_FEEDBACK_STATUSES = (
    "Pending",
    "Under Review",
    "Approved",
    "Rejected",
    "Resolved",
    "Trained",
)

VALID_FEEDBACK_TYPES = (
    "Correct Prediction",
    "Incorrect Food Identification",
    "Incorrect Quality Percentage",
    "Incorrect Freshness Classification",
    "Other Issue",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _normalize_status(status: str) -> str:
    if not status:
        return "Pending"
    mapping = {s.lower(): s for s in VALID_FEEDBACK_STATUSES}
    key = status.strip().lower()
    if key not in mapping:
        raise ValueError(f"Invalid feedback status '{status}'. Allowed: {VALID_FEEDBACK_STATUSES}")
    return mapping[key]


def init_db(db_path: str = DB_PATH):
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT DEFAULT 'guest',
                image_filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                image_url TEXT NOT NULL,
                gradcam_url TEXT,
                food_name TEXT NOT NULL,
                food_category TEXT NOT NULL,
                recognition_confidence REAL NOT NULL,
                quality_class TEXT NOT NULL,
                quality_label TEXT NOT NULL,
                quality_confidence REAL NOT NULL,
                quality_score REAL DEFAULT 0.0,
                freshness_level TEXT DEFAULT 'Unknown',
                is_uncertain INTEGER DEFAULT 0,
                is_supported INTEGER DEFAULT 1,
                defect_observations TEXT DEFAULT '[]',
                recommendations TEXT DEFAULT '[]',
                source_type TEXT DEFAULT 'upload',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id INTEGER NOT NULL,
                user_id TEXT DEFAULT 'guest',
                image_path TEXT NOT NULL,
                predicted_food TEXT NOT NULL,
                predicted_quality REAL DEFAULT 0.0,
                predicted_condition TEXT DEFAULT 'Unknown',
                feedback_type TEXT DEFAULT 'Other Issue',
                feedback_description TEXT DEFAULT '',
                is_correct INTEGER NOT NULL DEFAULT 0,
                corrected_food TEXT,
                corrected_category TEXT,
                corrected_quality TEXT,
                user_notes TEXT DEFAULT '',
                status TEXT DEFAULT 'Pending',
                admin_response TEXT DEFAULT '',
                reviewed_by TEXT,
                reviewed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT,
                FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL,
                version_tag TEXT NOT NULL,
                dataset_version TEXT DEFAULT 'v1',
                supported_classes TEXT DEFAULT '[]',
                model_path TEXT NOT NULL,
                backup_path TEXT,
                val_accuracy REAL,
                accuracy REAL,
                f1_score REAL,
                samples_trained INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT NOT NULL,
                feedback_samples_used INTEGER DEFAULT 0,
                rec_acc_before REAL,
                rec_acc_after REAL,
                qual_acc_before REAL,
                qual_acc_after REAL,
                promoted INTEGER DEFAULT 0,
                message TEXT DEFAULT '',
                started_at TEXT NOT NULL,
                finished_at TEXT
            );
            """
        )

        # Safe migrations for existing databases
        insp_cols = {r[1] for r in conn.execute("PRAGMA table_info(inspections)").fetchall()}
        if "quality_score" not in insp_cols:
            conn.execute("ALTER TABLE inspections ADD COLUMN quality_score REAL DEFAULT 0.0")
        if "freshness_level" not in insp_cols:
            conn.execute("ALTER TABLE inspections ADD COLUMN freshness_level TEXT DEFAULT 'Unknown'")

        fb_cols = {r[1] for r in conn.execute("PRAGMA table_info(feedback)").fetchall()}
        fb_migrations = [
            ("user_id", "TEXT DEFAULT 'guest'"),
            ("predicted_condition", "TEXT DEFAULT 'Unknown'"),
            ("feedback_type", "TEXT DEFAULT 'Other Issue'"),
            ("feedback_description", "TEXT DEFAULT ''"),
            ("admin_response", "TEXT DEFAULT ''"),
            ("updated_at", "TEXT"),
        ]
        for col_name, col_def in fb_migrations:
            if col_name not in fb_cols:
                conn.execute(f"ALTER TABLE feedback ADD COLUMN {col_name} {col_def}")

        # Normalize any legacy lowercase statuses
        for canonical in VALID_FEEDBACK_STATUSES:
            conn.execute(
                "UPDATE feedback SET status = ? WHERE LOWER(status) = ?",
                (canonical, canonical.lower()),
            )
        conn.execute("UPDATE feedback SET updated_at = created_at WHERE updated_at IS NULL")

        mv_cols = {r[1] for r in conn.execute("PRAGMA table_info(model_versions)").fetchall()}
        for col_name, col_def in [
            ("dataset_version", "TEXT DEFAULT 'v1'"),
            ("supported_classes", "TEXT DEFAULT '[]'"),
            ("val_accuracy", "REAL"),
        ]:
            if col_name not in mv_cols:
                conn.execute(f"ALTER TABLE model_versions ADD COLUMN {col_name} {col_def}")
        conn.commit()
    finally:
        conn.close()


def insert_inspection(record: dict, db_path: str = DB_PATH) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                user_id, image_filename, image_path, image_url, gradcam_url,
                food_name, food_category, recognition_confidence,
                quality_class, quality_label, quality_confidence,
                quality_score, freshness_level,
                is_uncertain, is_supported, defect_observations,
                recommendations, source_type, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("user_id", "guest"),
                record["image_filename"],
                record["image_path"],
                record["image_url"],
                record.get("gradcam_url"),
                record["food_name"],
                record["food_category"],
                float(record["recognition_confidence"]),
                record["quality_class"],
                record["quality_label"],
                float(record["quality_confidence"]),
                float(record.get("quality_score", 0.0)),
                record.get("freshness_level", "Unknown"),
                1 if record.get("is_uncertain") else 0,
                1 if record.get("is_supported", True) else 0,
                json.dumps(record.get("defect_observations", [])),
                json.dumps(record.get("recommendations", [])),
                record.get("source_type", "upload"),
                record.get("created_at") or utc_now_iso(),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_inspection(inspection_id: int, db_path: str = DB_PATH) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["defect_observations"] = json.loads(d.get("defect_observations") or "[]")
        d["recommendations"] = json.loads(d.get("recommendations") or "[]")
        return d
    finally:
        conn.close()


def list_inspections(limit: int = 50, offset: int = 0, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT i.*, f.id AS feedback_id, f.is_correct, f.corrected_food,
                   f.corrected_quality, f.feedback_type, f.feedback_description,
                   f.status AS feedback_status, f.admin_response
            FROM inspections i
            LEFT JOIN feedback f ON f.id = (
                SELECT id FROM feedback WHERE inspection_id = i.id ORDER BY id DESC LIMIT 1
            )
            ORDER BY i.id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        results = []
        for row in rows:
            d = dict(row)
            d["defect_observations"] = json.loads(d.get("defect_observations") or "[]")
            d["recommendations"] = json.loads(d.get("recommendations") or "[]")
            results.append(d)
        return results
    finally:
        conn.close()


def _format_feedback_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["feedback_id"] = d["id"]
    d["food_name"] = d.get("predicted_food")
    d["feedback_status"] = d.get("status")
    return d


def insert_feedback(
    inspection_id: int,
    feedback_type: str = "Correct Prediction",
    feedback_description: str = "",
    is_correct: bool = False,
    corrected_food: str = None,
    corrected_category: str = None,
    corrected_quality: str = None,
    user_id: str = "guest",
    db_path: str = DB_PATH,
) -> int:
    insp = get_inspection(inspection_id, db_path)
    if not insp:
        raise ValueError(f"Inspection ID {inspection_id} not found.")

    if feedback_type not in VALID_FEEDBACK_TYPES:
        raise ValueError(f"Invalid feedback_type '{feedback_type}'.")

    conn = get_connection(db_path)
    try:
        # Prevent duplicate submissions for the same inspection & user
        existing = conn.execute(
            "SELECT id, status FROM feedback WHERE inspection_id = ? AND user_id = ?",
            (inspection_id, user_id),
        ).fetchone()
        if existing:
            raise ValueError(
                f"Feedback #{existing['id']} has already been submitted for inspection #{inspection_id} (status: {existing['status']})."
            )

        now = utc_now_iso()
        cur = conn.execute(
            """
            INSERT INTO feedback (
                inspection_id, user_id, image_path, predicted_food,
                predicted_quality, predicted_condition, feedback_type,
                feedback_description, is_correct, corrected_food,
                corrected_category, corrected_quality, user_notes,
                status, admin_response, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending', '', ?, ?)
            """,
            (
                inspection_id,
                user_id,
                insp["image_path"],
                insp["food_name"],
                float(insp.get("quality_score") or 0.0),
                insp.get("quality_label") or insp.get("quality_class") or "Unknown",
                feedback_type,
                feedback_description.strip(),
                1 if is_correct else 0,
                corrected_food or insp["food_name"],
                corrected_category or insp["food_category"],
                corrected_quality or insp["quality_class"],
                feedback_description.strip(),
                now,
                now,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_feedback_by_id(feedback_id: int, db_path: str = DB_PATH) -> dict | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT f.*, i.image_url, i.food_category, i.recognition_confidence,
                   i.quality_confidence, i.quality_score, i.freshness_level
            FROM feedback f
            JOIN inspections i ON i.id = f.inspection_id
            WHERE f.id = ?
            """,
            (feedback_id,),
        ).fetchone()
        return _format_feedback_row(row) if row else None
    finally:
        conn.close()


def get_feedback_by_inspection(inspection_id: int, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT f.*, i.image_url, i.food_category, i.recognition_confidence,
                   i.quality_confidence, i.quality_score, i.freshness_level
            FROM feedback f
            JOIN inspections i ON i.id = f.inspection_id
            WHERE f.inspection_id = ?
            ORDER BY f.id DESC
            """,
            (inspection_id,),
        ).fetchall()
        return [_format_feedback_row(r) for r in rows]
    finally:
        conn.close()


def list_feedback(status: str = None, search: str = None, limit: int = 100, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    try:
        clauses = []
        params = []
        if status and status.lower() != "all":
            norm = _normalize_status(status)
            clauses.append("LOWER(f.status) = LOWER(?)")
            params.append(norm)
        if search:
            like = f"%{search.strip()}%"
            clauses.append(
                "(f.predicted_food LIKE ? OR f.corrected_food LIKE ? OR f.feedback_type LIKE ? "
                "OR f.feedback_description LIKE ? OR CAST(f.inspection_id AS TEXT) LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"""
            SELECT f.*, i.image_url, i.food_category, i.recognition_confidence,
                   i.quality_confidence, i.quality_score, i.freshness_level
            FROM feedback f
            JOIN inspections i ON i.id = f.inspection_id
            {where_sql}
            ORDER BY f.id DESC LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        return [_format_feedback_row(r) for r in rows]
    finally:
        conn.close()


def update_feedback_status(
    feedback_id: int,
    status: str,
    admin_response: str = None,
    reviewer: str = "admin",
    db_path: str = DB_PATH,
) -> dict | None:
    norm_status = _normalize_status(status)
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        if admin_response is not None:
            cur = conn.execute(
                """
                UPDATE feedback
                SET status = ?, admin_response = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (norm_status, admin_response.strip(), reviewer, now, now, feedback_id),
            )
        else:
            cur = conn.execute(
                """
                UPDATE feedback
                SET status = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (norm_status, reviewer, now, now, feedback_id),
            )
        conn.commit()
        if cur.rowcount == 0:
            return None
    finally:
        conn.close()
    return get_feedback_by_id(feedback_id, db_path)


def delete_feedback(feedback_id: int, db_path: str = DB_PATH) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def record_model_version(
    model_type: str,
    version_tag: str,
    model_path: str,
    backup_path: str = None,
    accuracy: float = None,
    val_accuracy: float = None,
    f1_score: float = None,
    samples_trained: int = 0,
    dataset_version: str = "v1",
    supported_classes: list = None,
    notes: str = "",
    set_active: bool = True,
    db_path: str = DB_PATH,
) -> int:
    conn = get_connection(db_path)
    try:
        if set_active:
            conn.execute("UPDATE model_versions SET is_active = 0 WHERE model_type = ?", (model_type,))
        cur = conn.execute(
            """
            INSERT INTO model_versions (
                model_type, version_tag, dataset_version, supported_classes,
                model_path, backup_path, val_accuracy, accuracy, f1_score,
                samples_trained, is_active, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_type,
                version_tag,
                dataset_version,
                json.dumps(supported_classes or []),
                model_path,
                backup_path,
                val_accuracy,
                accuracy,
                f1_score,
                samples_trained,
                1 if set_active else 0,
                notes,
                utc_now_iso(),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_model_versions(model_type: str = None, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    try:
        if model_type:
            rows = conn.execute(
                "SELECT * FROM model_versions WHERE model_type = ? ORDER BY id DESC",
                (model_type,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def create_training_run(feedback_samples_used: int, db_path: str = DB_PATH) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO training_runs (status, feedback_samples_used, started_at) VALUES ('running', ?, ?)",
            (feedback_samples_used, utc_now_iso()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def finish_training_run(
    run_id: int,
    status: str,
    rec_acc_before: float = None,
    rec_acc_after: float = None,
    qual_acc_before: float = None,
    qual_acc_after: float = None,
    promoted: bool = False,
    message: str = "",
    db_path: str = DB_PATH,
):
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE training_runs
            SET status = ?, rec_acc_before = ?, rec_acc_after = ?,
                qual_acc_before = ?, qual_acc_after = ?, promoted = ?,
                message = ?, finished_at = ?
            WHERE id = ?
            """,
            (
                status,
                rec_acc_before,
                rec_acc_after,
                qual_acc_before,
                qual_acc_after,
                1 if promoted else 0,
                message,
                utc_now_iso(),
                run_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_training_runs(limit: int = 20, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM training_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_dashboard_stats(db_path: str = DB_PATH) -> dict:
    conn = get_connection(db_path)
    try:
        total_scans = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        total_fb = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        pending_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'pending'").fetchone()[0]
        review_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'under review'").fetchone()[0]
        approved_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'approved'").fetchone()[0]
        rejected_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'rejected'").fetchone()[0]
        resolved_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'resolved'").fetchone()[0]
        trained_fb = conn.execute("SELECT COUNT(*) FROM feedback WHERE LOWER(status) = 'trained'").fetchone()[0]
        total_runs = conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
        return {
            "total_scans": total_scans,
            "total_feedback": total_fb,
            "pending_feedback": pending_fb,
            "under_review_feedback": review_fb,
            "approved_feedback": approved_fb,
            "rejected_feedback": rejected_fb,
            "resolved_feedback": resolved_fb,
            "trained_feedback": trained_fb,
            "total_training_runs": total_runs,
        }
    finally:
        conn.close()
