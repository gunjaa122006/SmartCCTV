"""
VisionScan — Database layer  (Goal 2: file-oriented schema)
===========================================================
Tables
------
  footage_files      — one row per uploaded video file
  detected_instances — one row per detected object in every sampled frame
  searches           — audit log of user searches
"""

import sqlite3
import os
import json
from datetime import datetime
from pathlib import Path

DB_PATH = str(Path(__file__).parent.parent / "data" / "visionscan.db")


# ─────────────────────────────────────────────────────────────────────────────
# Connection helper
# ─────────────────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ─────────────────────────────────────────────────────────────────────────────
# Schema creation
# ─────────────────────────────────────────────────────────────────────────────

def init_db():
    """Create all tables and indexes if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db()
    c = conn.cursor()

    # ── footage_files ─────────────────────────────────────────────────────────
    # One row per uploaded CCTV video file.
    c.execute("""
        CREATE TABLE IF NOT EXISTS footage_files (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            filename         TEXT NOT NULL,
            filepath         TEXT NOT NULL,
            camera_id        TEXT,
            duration_seconds REAL,
            fps              REAL DEFAULT 25,
            total_frames     INTEGER DEFAULT 0,
            processed_frames INTEGER DEFAULT 0,
            progress         REAL DEFAULT 0,
            status           TEXT DEFAULT 'pending',
            -- 'pending' | 'processing' | 'completed' | 'failed'
            error_msg        TEXT,
            created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            finished_at      TIMESTAMP
        )
    """)

    # ── detected_instances ────────────────────────────────────────────────────
    # One row per detected object per sampled frame.
    c.execute("""
        CREATE TABLE IF NOT EXISTS detected_instances (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            footage_id       INTEGER NOT NULL,
            frame_num        INTEGER NOT NULL,
            timestamp_seconds REAL NOT NULL,
            camera_id        TEXT,
            object_type      TEXT NOT NULL,
            -- 'person','car','van','truck','motorcycle','bus',
            --  'bicycle','backpack','handbag','knife', ...
            confidence       REAL,
            bbox             TEXT,
            -- JSON string: [x1, y1, x2, y2]
            crop_path        TEXT,
            -- path to cropped object image on disk
            frame_path       TEXT,
            -- path to full frame thumbnail on disk
            face_embedding   BLOB,
            -- InsightFace 512-D float32 vector (raw bytes)
            body_embedding   BLOB,
            -- OSNet 512-D float32 vector (raw bytes)
            clip_embedding   BLOB,
            -- CLIP 512-D vector for NL search (reserved, future)
            attributes_json  TEXT,
            -- JSON: {dominant_color, camera_id, pattern, ...}
            FOREIGN KEY (footage_id) REFERENCES footage_files(id)
        )
    """)

    # ── Indexes ───────────────────────────────────────────────────────────────
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_instances_type
        ON detected_instances(object_type)
    """)
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_instances_footage
        ON detected_instances(footage_id)
    """)
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_instances_ts
        ON detected_instances(timestamp_seconds)
    """)
    c.execute("""
        CREATE INDEX IF NOT EXISTS idx_instances_has_body
        ON detected_instances(footage_id, object_type)
        WHERE body_embedding IS NOT NULL
    """)

    # ── searches ──────────────────────────────────────────────────────────────
    c.execute("""
        CREATE TABLE IF NOT EXISTS searches (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            type         TEXT NOT NULL,
            query        TEXT,
            footage_ids  TEXT,
            result_count INTEGER DEFAULT 0,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    print("[DB] Schema ready:", DB_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# footage_files helpers
# ─────────────────────────────────────────────────────────────────────────────

def create_footage(filename: str, filepath: str, camera_id: str = "CAM-1") -> int:
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO footage_files (filename, filepath, camera_id) VALUES (?,?,?)",
        (filename, filepath, camera_id),
    )
    fid = c.lastrowid
    conn.commit()
    conn.close()
    return fid


def update_footage(footage_id: int, **kwargs):
    if not kwargs:
        return
    conn = get_db()
    cols = ", ".join(f"{k}=?" for k in kwargs)
    vals = list(kwargs.values()) + [footage_id]
    conn.execute(f"UPDATE footage_files SET {cols} WHERE id=?", vals)
    conn.commit()
    conn.close()


def get_footage(footage_id: int) -> dict | None:
    conn = get_db()
    row = conn.execute(
        "SELECT * FROM footage_files WHERE id=?", (footage_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def list_footage() -> list:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM footage_files ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_footage(footage_id: int):
    """Remove a footage file and all its detected instances."""
    conn = get_db()
    conn.execute("DELETE FROM detected_instances WHERE footage_id=?", (footage_id,))
    conn.execute("DELETE FROM footage_files WHERE id=?", (footage_id,))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# detected_instances helpers
# ─────────────────────────────────────────────────────────────────────────────

def insert_instance(
    footage_id: int,
    frame_num: int,
    timestamp_seconds: float,
    camera_id: str,
    object_type: str,
    confidence: float,
    bbox: list,          # [x1, y1, x2, y2]
    crop_path: str | None = None,
    frame_path: str | None = None,
    face_embedding: bytes | None = None,
    body_embedding: bytes | None = None,
    clip_embedding: bytes | None = None,
    attributes: dict | None = None,
) -> int:
    conn = get_db()
    c = conn.cursor()
    c.execute(
        """INSERT INTO detected_instances
           (footage_id, frame_num, timestamp_seconds, camera_id, object_type,
            confidence, bbox, crop_path, frame_path,
            face_embedding, body_embedding, clip_embedding, attributes_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            footage_id, frame_num, timestamp_seconds, camera_id, object_type,
            confidence, json.dumps(bbox), crop_path, frame_path,
            face_embedding, body_embedding, clip_embedding,
            json.dumps(attributes) if attributes else None,
        ),
    )
    iid = c.lastrowid
    conn.commit()
    conn.close()
    return iid


def bulk_insert_instances(rows: list):
    """
    Fast batch insert.
    Each item in rows must be a dict with the same keys as insert_instance params.
    """
    if not rows:
        return
    conn = get_db()
    c = conn.cursor()
    c.executemany(
        """INSERT INTO detected_instances
           (footage_id, frame_num, timestamp_seconds, camera_id, object_type,
            confidence, bbox, crop_path, frame_path,
            face_embedding, body_embedding, clip_embedding, attributes_json)
           VALUES (:footage_id,:frame_num,:timestamp_seconds,:camera_id,:object_type,
                   :confidence,:bbox,:crop_path,:frame_path,
                   :face_embedding,:body_embedding,:clip_embedding,:attributes_json)""",
        rows,
    )
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Search audit log
# ─────────────────────────────────────────────────────────────────────────────

def log_search(search_type: str, query: str, footage_ids: list, result_count: int):
    conn = get_db()
    conn.execute(
        "INSERT INTO searches (type, query, footage_ids, result_count) VALUES (?,?,?,?)",
        (search_type, query, json.dumps(footage_ids), result_count),
    )
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def get_stats() -> dict:
    conn = get_db()
    stats = {}
    stats["total_jobs"] = conn.execute(
        "SELECT COUNT(*) FROM footage_files"
    ).fetchone()[0]
    stats["total_frames"] = conn.execute(
        "SELECT COUNT(DISTINCT (footage_id || '_' || frame_num)) FROM detected_instances"
    ).fetchone()[0]
    stats["total_detections"] = conn.execute(
        "SELECT COUNT(*) FROM detected_instances"
    ).fetchone()[0]
    stats["total_searches"] = conn.execute(
        "SELECT COUNT(*) FROM searches"
    ).fetchone()[0]
    stats["indexed_people"] = conn.execute(
        "SELECT COUNT(*) FROM detected_instances WHERE object_type='person'"
    ).fetchone()[0]
    stats["jobs_done"] = conn.execute(
        "SELECT COUNT(*) FROM footage_files WHERE status='completed'"
    ).fetchone()[0]
    stats["jobs_running"] = conn.execute(
        "SELECT COUNT(*) FROM footage_files WHERE status='processing'"
    ).fetchone()[0]
    conn.close()
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compat shims  (so app.py keeps working with minimal changes)
# ─────────────────────────────────────────────────────────────────────────────

def create_job(name: str, filename: str, filepath: str, camera_id: str = "CAM-1") -> int:
    """Alias: create_footage — kept for API compatibility."""
    return create_footage(filename=filename, filepath=filepath, camera_id=camera_id)


def update_job(job_id: int, **kwargs):
    """Alias: update_footage — translates old field names."""
    mapping = {
        "status":  lambda v: ("status", "completed" if v == "done" else v),
        "progress": lambda v: ("progress", v),
        "fps":      lambda v: ("fps", v),
        "total_frames": lambda v: ("total_frames", v),
        "duration_sec": lambda v: ("duration_seconds", v),
        "processed_frames": lambda v: ("processed_frames", v),
        "error_msg": lambda v: ("error_msg", v),
        "finished_at": lambda v: ("finished_at", v),
    }
    translated = {}
    for k, v in kwargs.items():
        if k in mapping:
            nk, nv = mapping[k](v)
            translated[nk] = nv
        else:
            translated[k] = v
    update_footage(job_id, **translated)


def get_job(job_id: int) -> dict | None:
    """Alias: get_footage with old-style field names."""
    row = get_footage(job_id)
    if not row:
        return None
    # Translate back to old-style names expected by app.py
    row["id"] = row["id"]
    row["name"] = row["filename"]
    row["duration_sec"] = row.get("duration_seconds", 0)
    row["status"] = "done" if row["status"] == "completed" else row["status"]
    return row


def list_jobs() -> list:
    """Alias: list_footage with old-style field names."""
    rows = list_footage()
    out = []
    for r in rows:
        r["name"] = r["filename"]
        r["duration_sec"] = r.get("duration_seconds", 0)
        r["status"] = "done" if r["status"] == "completed" else r["status"]
        out.append(r)
    return out
