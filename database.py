"""
database.py — SQLite setup and helper functions
Creates two tables:
  datasets  — metadata for each uploaded CSV
  records   — the actual row data (stored as JSON per row)
"""

import sqlite3
import json
import os

DB_PATH = "fraud_data.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL,
            row_count  INTEGER NOT NULL,
            col_count  INTEGER NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER NOT NULL,
            row_data   TEXT    NOT NULL,          -- JSON string of one row
            label      INTEGER NOT NULL DEFAULT 0, -- 0=legit, 1=fraud
            FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        )
    """)
    conn.commit()
    conn.close()


def save_dataset(name: str, rows: list, labels: list) -> int:
    """
    Persist a dataset to SQLite.
    rows   : list of dicts (one per CSV row, excluding Class column)
    labels : list of int (0 or 1)
    Returns the new dataset id.
    """
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        "INSERT INTO datasets (name, row_count, col_count) VALUES (?,?,?)",
        (name, len(rows), len(rows[0]) if rows else 0)
    )
    dataset_id = cur.lastrowid
    cur.executemany(
        "INSERT INTO records (dataset_id, row_data, label) VALUES (?,?,?)",
        [(dataset_id, json.dumps(r), int(l)) for r, l in zip(rows, labels)]
    )
    conn.commit()
    conn.close()
    return dataset_id


def load_dataset(dataset_id: int):
    """Return (rows, labels) for a given dataset id."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute(
        "SELECT row_data, label FROM records WHERE dataset_id=? ORDER BY id",
        (dataset_id,)
    )
    rows, labels = [], []
    for r in cur.fetchall():
        rows.append(json.loads(r["row_data"]))
        labels.append(r["label"])
    conn.close()
    return rows, labels


def list_datasets():
    """Return all dataset metadata rows."""
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("SELECT * FROM datasets ORDER BY created_at DESC")
    result = [dict(r) for r in cur.fetchall()]
    conn.close()
    return result


def delete_dataset(dataset_id: int):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("DELETE FROM records WHERE dataset_id=?", (dataset_id,))
    cur.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
    conn.commit()
    conn.close()
