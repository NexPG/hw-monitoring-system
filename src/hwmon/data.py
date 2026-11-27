"""Загрузка и подготовка датасета Adult Income.

Источник: OpenML (adult, version=2). Если OpenML недоступен, данные
скачиваются напрямую из UCI ML Repository.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, RANDOM_STATE, TARGET_COL, ensure_dirs

log = logging.getLogger(__name__)

RAW_PATH = DATA_DIR / "adult_raw.csv"
TRAIN_PATH = DATA_DIR / "train.csv"
REFERENCE_PATH = DATA_DIR / "reference.csv"
STREAM_PATH = DATA_DIR / "stream.csv"

DROP_COLS = ["fnlwgt", "education"]
CAT_COLS = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
NUM_COLS = [
    "age",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]
FEATURE_COLS = NUM_COLS + CAT_COLS

UCI_TRAIN_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
UCI_TEST_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
)
UCI_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]


def _download_from_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if TARGET_COL not in df.columns:
        df[TARGET_COL] = bunch.target
    return df


def _download_from_uci() -> pd.DataFrame:
    train = pd.read_csv(
        UCI_TRAIN_URL,
        names=UCI_COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )
    test = pd.read_csv(
        UCI_TEST_URL,
        names=UCI_COLUMNS,
        na_values="?",
        skipinitialspace=True,
        skiprows=1,
    )
    return pd.concat([train, test], ignore_index=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    text_cols = [c for c in CAT_COLS + [TARGET_COL] if c in df.columns]
    for col in text_cols:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .str.rstrip(".")
            .replace({"": pd.NA, "?": pd.NA})
        )

    target = df[TARGET_COL].astype("string").str.replace(".", "", regex=False).str.strip()
    df[TARGET_COL] = target.map({"<=50K": 0, ">50K": 1})
    if df[TARGET_COL].isna().any():
        bad = sorted(target[df[TARGET_COL].isna()].dropna().unique().tolist())
        raise ValueError(f"Не удалось разобрать целевую переменную: {bad}")

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df[FEATURE_COLS + [TARGET_COL]]

    # Пропуски в категориальных признаках помечаем отдельной категорией:
    # так CatBoost гарантированно их принимает.
    for col in CAT_COLS:
        df[col] = df[col].astype("string").fillna("unknown").astype(object)

    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df.reset_index(drop=True)


def _normalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит типы после чтения CSV к тому, что ожидает CatBoost.

    В pandas 3 строки по умолчанию получают dtype ``str``; CatBoost
    надёжнее работает с классическим ``object``.
    """
    df = df.copy()
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("unknown").astype(object)
    for col in NUM_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def load_raw(force: bool = False) -> pd.DataFrame:
    """Возвращает очищенный датасет, по возможности из локального кэша."""
    ensure_dirs()
    if RAW_PATH.exists() and not force:
        return pd.read_csv(RAW_PATH)

    try:
        log.info("Скачиваю датасет Adult Income с OpenML…")
        raw = _download_from_openml()
    except Exception as exc:  # pragma: no cover - зависит от сети
        log.warning("OpenML недоступен (%s), скачиваю с UCI…", exc)
        raw = _download_from_uci()

    df = _clean(raw)
    df.to_csv(RAW_PATH, index=False)
    log.info("Датасет сохранён: %s (%d строк)", RAW_PATH, len(df))
    return df


def prepare_data(force: bool = False) -> Dict[str, pd.DataFrame]:
    """Готовит train/reference/stream (60/20/20) и кэширует их на диск."""
    ensure_dirs()
    if not force and all(p.exists() for p in (TRAIN_PATH, REFERENCE_PATH, STREAM_PATH)):
        return {
            "train": _normalize_dtypes(pd.read_csv(TRAIN_PATH)),
            "reference": _normalize_dtypes(pd.read_csv(REFERENCE_PATH)),
            "stream": _normalize_dtypes(pd.read_csv(STREAM_PATH)),
        }

    df = load_raw(force=force)
    train, rest = train_test_split(
        df,
        test_size=0.40,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    reference, stream = train_test_split(
        rest,
        test_size=0.50,
        stratify=rest[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    splits = {"train": train, "reference": reference, "stream": stream}
    for name, part in splits.items():
        part.to_csv(DATA_DIR / f"{name}.csv", index=False)
        log.info("%s: %d строк, доля positive=%.3f", name, len(part), part[TARGET_COL].mean())
    return splits


def load_splits() -> Dict[str, pd.DataFrame]:
    return prepare_data(force=False)


def positive_rate(df: pd.DataFrame) -> float:
    return float(df[TARGET_COL].mean())


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Короткая сводка по колонкам для дашборда."""
    rows = []
    for col in FEATURE_COLS:
        series = df[col]
        if col in NUM_COLS:
            rows.append(
                {
                    "Признак": col,
                    "Тип": "числовой",
                    "Пропуски": int(series.isna().sum()),
                    "Уникальных": int(series.nunique(dropna=True)),
                    "Среднее": round(float(series.mean()), 3),
                }
            )
        else:
            rows.append(
                {
                    "Признак": col,
                    "Тип": "категориальный",
                    "Пропуски": int(series.isna().sum()),
                    "Уникальных": int(series.nunique(dropna=True)),
                    "Среднее": np.nan,
                }
            )
    return pd.DataFrame(rows)
