"""Общие настройки проекта.

Все пути можно переопределить переменными окружения, чтобы не трогать код.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("HWM_DATA_DIR", ROOT_DIR / "data"))
ARTIFACT_DIR = Path(os.getenv("HWM_ARTIFACT_DIR", ROOT_DIR / "artifacts"))
REPORT_DIR = ARTIFACT_DIR / "reports"
BATCH_DIR = DATA_DIR / "batches"
DB_PATH = Path(os.getenv("HWM_DB_PATH", DATA_DIR / "monitoring.db"))
MODEL_PATH = ARTIFACT_DIR / "model.cbm"
MODEL_META_PATH = ARTIFACT_DIR / "model_meta.json"

PUSHGATEWAY_URL = os.getenv("HWM_PUSHGATEWAY_URL", "http://localhost:9091")
PROMETHEUS_URL = os.getenv("HWM_PROMETHEUS_URL", "http://localhost:9090")
GRAFANA_URL = os.getenv("HWM_GRAFANA_URL", "http://localhost:3000")

TARGET_COL = "income"
SENSITIVE_COL = "sex"
POSITIVE_LABEL = 1

RANDOM_STATE = 42
BATCH_SIZE = 2500
LABEL_SHIFT_POSITIVE_RATE = 0.05
AGE_SHIFT_YEARS = 5

# Пороги для алертов (используются и в Prometheus, и в дашборде).
F1_ALERT_THRESHOLD = 0.68
DRIFT_SHARE_ALERT_THRESHOLD = 0.30
DP_DIFF_ALERT_THRESHOLD = 0.20

PHASES = ("clean", "age_shift", "label_shift", "combined")

PHASE_LABELS = {
    "clean": "Чистый батч",
    "age_shift": "Сдвиг age +5 лет",
    "label_shift": "Сдвиг распределения классов",
    "combined": "Комбинированный дрифт",
}


def ensure_dirs() -> None:
    """Создаёт каталоги, которые нужны пайплайну."""
    for path in (DATA_DIR, ARTIFACT_DIR, REPORT_DIR, BATCH_DIR):
        path.mkdir(parents=True, exist_ok=True)
