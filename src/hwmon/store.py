"""Хранилище результатов мониторинга на SQLite.

Одна таблица на сущность: прогоны обучения, батчи, дрифт по признакам
и fairness по группам. Этого достаточно для дашборда и не тянет
внешнюю СУБД.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import DB_PATH, ensure_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    meta TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batches (
    run_id TEXT NOT NULL,
    batch_id INTEGER NOT NULL,
    phase TEXT NOT NULL,
    created_at TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    positive_rate REAL NOT NULL,
    f1 REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    roc_auc REAL NOT NULL,
    accuracy REAL NOT NULL,
    drift_share REAL NOT NULL,
    dataset_drift INTEGER NOT NULL,
    target_drift INTEGER NOT NULL DEFAULT 0,
    target_drift_pvalue REAL,
    dp_diff REAL NOT NULL,
    eo_diff REAL NOT NULL,
    report_file TEXT,
    PRIMARY KEY (run_id, batch_id)
);

CREATE TABLE IF NOT EXISTS feature_drift (
    run_id TEXT NOT NULL,
    batch_id INTEGER NOT NULL,
    feature TEXT NOT NULL,
    drift_score REAL,
    drifted INTEGER NOT NULL,
    method TEXT,
    PRIMARY KEY (run_id, batch_id, feature)
);

CREATE TABLE IF NOT EXISTS fairness (
    run_id TEXT NOT NULL,
    batch_id INTEGER NOT NULL,
    sex TEXT NOT NULL,
    n INTEGER NOT NULL,
    selection_rate REAL NOT NULL,
    tpr REAL NOT NULL,
    fpr REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    PRIMARY KEY (run_id, batch_id, sex)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Optional[Path] = None):
    ensure_dirs()
    path = Path(db_path or DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def _json_default(value: Any):
    import numpy as np

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save_run(
    run_id: str,
    dataset: str,
    model: str,
    meta: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (run_id, created_at, dataset, model, meta)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                created_at=excluded.created_at,
                dataset=excluded.dataset,
                model=excluded.model,
                meta=excluded.meta
            """,
            (
                run_id,
                meta.get("created_at", _now()),
                dataset,
                model,
                json.dumps(meta, ensure_ascii=False, default=_json_default),
            ),
        )


def get_active_run(db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["meta"] = json.loads(result["meta"])
    return result


def next_batch_id(run_id: str, db_path: Optional[Path] = None) -> int:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(batch_id), -1) AS max_id FROM batches WHERE run_id=?",
            (run_id,),
        ).fetchone()
    return int(row["max_id"]) + 1


def save_batch(
    run_id: str,
    batch: Dict[str, Any],
    feature_drift: Iterable[Dict[str, Any]],
    fairness_groups: Iterable[Dict[str, Any]],
    db_path: Optional[Path] = None,
) -> None:
    batch = dict(batch)
    batch.setdefault("created_at", _now())
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO batches (
                run_id, batch_id, phase, created_at, n_rows, positive_rate,
                f1, precision, recall, roc_auc, accuracy,
                drift_share, dataset_drift, target_drift, target_drift_pvalue,
                dp_diff, eo_diff, report_file
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                batch["batch_id"],
                batch["phase"],
                batch["created_at"],
                batch["n_rows"],
                batch["positive_rate"],
                batch["f1"],
                batch["precision"],
                batch["recall"],
                batch["roc_auc"],
                batch["accuracy"],
                batch["drift_share"],
                int(batch["dataset_drift"]),
                int(batch.get("target_drift", 0)),
                batch.get("target_drift_pvalue"),
                batch["dp_diff"],
                batch["eo_diff"],
                batch.get("report_file"),
            ),
        )
        conn.execute(
            "DELETE FROM feature_drift WHERE run_id=? AND batch_id=?",
            (run_id, batch["batch_id"]),
        )
        conn.executemany(
            """
            INSERT INTO feature_drift (run_id, batch_id, feature, drift_score, drifted, method)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    batch["batch_id"],
                    item["feature"],
                    item.get("drift_score"),
                    int(item["drifted"]),
                    item.get("method"),
                )
                for item in feature_drift
            ],
        )
        conn.execute(
            "DELETE FROM fairness WHERE run_id=? AND batch_id=?",
            (run_id, batch["batch_id"]),
        )
        conn.executemany(
            """
            INSERT INTO fairness (run_id, batch_id, sex, n, selection_rate, tpr, fpr, precision, recall, f1)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    batch["batch_id"],
                    item["sex"],
                    item["n"],
                    item["selection_rate"],
                    item["tpr"],
                    item["fpr"],
                    item["precision"],
                    item["recall"],
                    item["f1"],
                )
                for item in fairness_groups
            ],
        )


def fetch_batches(
    run_id: str, db_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM batches WHERE run_id=? ORDER BY batch_id",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def latest_batch(
    run_id: str, db_path: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM batches WHERE run_id=? ORDER BY batch_id DESC LIMIT 1",
            (run_id,),
        ).fetchone()
    return dict(row) if row else None


def fetch_feature_drift(
    run_id: str, batch_id: int, db_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM feature_drift WHERE run_id=? AND batch_id=? ORDER BY drift_score DESC",
            (run_id, batch_id),
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_fairness(
    run_id: str, batch_id: int, db_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM fairness WHERE run_id=? AND batch_id=? ORDER BY sex",
            (run_id, batch_id),
        ).fetchall()
    return [dict(r) for r in rows]


def clear_batches(run_id: str, db_path: Optional[Path] = None) -> None:
    with connect(db_path) as conn:
        for table in ("feature_drift", "fairness", "batches"):
            conn.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
