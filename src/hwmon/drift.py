"""Симуляция дрифта и поиск дрифта через Evidently."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from . import data as data_module
from .config import (
    AGE_SHIFT_YEARS,
    LABEL_SHIFT_POSITIVE_RATE,
    REPORT_DIR,
    TARGET_COL,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Симуляция дрифта
# ---------------------------------------------------------------------------
def apply_drift(
    df: pd.DataFrame,
    phase: str,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Применяет к батчу преобразование, соответствующее фазе.

    clean       — без изменений;
    age_shift   — возраст +5 лет;
    label_shift — пересемплирование до 60% положительного класса;
    combined    — оба преобразования.
    """
    rng = rng or np.random.default_rng(42)
    result = df.copy()

    if phase in ("age_shift", "combined"):
        result["age"] = (result["age"] + AGE_SHIFT_YEARS).clip(17, 90)

    if phase in ("label_shift", "combined"):
        n = len(result)
        n_positive = int(round(LABEL_SHIFT_POSITIVE_RATE * n))
        positive = result[result[TARGET_COL] == 1]
        negative = result[result[TARGET_COL] == 0]

        pos_sample = positive.sample(
            n=n_positive,
            replace=len(positive) < n_positive,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        neg_sample = negative.sample(
            n=n - n_positive,
            replace=len(negative) < (n - n_positive),
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        result = (
            pd.concat([pos_sample, neg_sample])
            .sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
            .reset_index(drop=True)
        )

    return result


# ---------------------------------------------------------------------------
# Evidently
# ---------------------------------------------------------------------------
def _fallback_pvalue(reference: pd.Series, current: pd.Series) -> tuple[float, str]:
    """Резервный расчёт, если Evidently вернул неожиданный формат."""
    ref = reference.dropna()
    cur = current.dropna()
    if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
        p_value = float(ks_2samp(ref, cur).pvalue)
        return p_value, "K-S p_value (fallback)"

    categories = pd.Index(sorted(set(ref.astype(str)) | set(cur.astype(str))))
    ref_counts = ref.astype(str).value_counts().reindex(categories, fill_value=0)
    cur_counts = cur.astype(str).value_counts().reindex(categories, fill_value=0)
    observed = np.vstack([ref_counts.to_numpy(), cur_counts.to_numpy()])
    mask = observed.sum(axis=0) > 0
    observed = observed[:, mask]
    if observed.shape[1] < 2:
        return 1.0, "chi-square (fallback)"
    p_value = float(chi2_contingency(observed).pvalue)
    return p_value, "chi-square p_value (fallback)"


def _run_evidently(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    report_name: str,
    save_report: bool = True,
) -> Dict[str, Any]:
    from evidently import Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset

    report = Report(
        metrics=[
            DataDriftPreset(
                columns=data_module.FEATURE_COLS,
                num_method="ks",
                cat_method="chisquare",
                threshold=0.05,
            ),
            ValueDrift(column=TARGET_COL, method="chisquare"),
        ]
    )
    snapshot = report.run(reference_data=reference, current_data=current)
    if save_report:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(REPORT_DIR / report_name))
    return snapshot.dict()


def analyze_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    batch_id: int,
    phase: str,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Считает дрифт через Evidently и сохраняет HTML-отчёт.

    Возвращает:
      drift_share   — доля признаков с дрифтом (без таргета);
      dataset_drift — флаг дрифта датасета;
      features      — список словарей по признакам;
      target        — дрифт целевой переменной;
      report_file   — имя HTML-файла.
    """
    ref = reference[data_module.FEATURE_COLS + [TARGET_COL]].copy()
    cur = current[data_module.FEATURE_COLS + [TARGET_COL]].copy()

    report_name = f"drift_batch_{batch_id:03d}_{phase}.html"
    try:
        snapshot = _run_evidently(ref, cur, report_name, save_report=save_report)
    except Exception as exc:  # pragma: no cover - защита от смены API Evidently
        log.warning("Evidently не отработал (%s), считаю дрифт вручную", exc)
        snapshot = {}

    metrics = snapshot.get("metrics", []) if isinstance(snapshot, dict) else []
    features: Dict[str, Dict[str, Any]] = {}
    target: Optional[Dict[str, Any]] = None
    drift_share: Optional[float] = None
    dataset_drift: Optional[bool] = None

    for metric in metrics:
        config = metric.get("config", {}) or {}
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount"):
            if isinstance(value, dict):
                drift_share = float(value.get("share", 0.0))
            threshold = float(config.get("drift_share", 0.5))
            if drift_share is not None:
                dataset_drift = drift_share >= threshold
        elif metric_type.endswith("ValueDrift"):
            column = config.get("column")
            if column is None or value is None:
                continue
            entry = {
                "p_value": float(value),
                "method": str(config.get("method", "—")),
                "threshold": float(config.get("threshold", 0.05)),
            }
            if column == TARGET_COL:
                target = entry
            else:
                features[column] = entry

    if not features:
        log.warning("Не удалось разобрать метрики Evidently, включаю fallback")
        for column in data_module.FEATURE_COLS:
            p_value, method = _fallback_pvalue(ref[column], cur[column])
            features[column] = {"p_value": p_value, "method": method, "threshold": 0.05}

    if target is None:
        p_value, method = _fallback_pvalue(ref[TARGET_COL], cur[TARGET_COL])
        target = {"p_value": p_value, "method": method, "threshold": 0.05}

    if drift_share is None:
        drift_share = float(
            np.mean([f["p_value"] < f["threshold"] for f in features.values()])
        )
        dataset_drift = drift_share >= 0.5

    feature_rows = []
    for column in data_module.FEATURE_COLS:
        entry = features.get(
            column, {"p_value": 1.0, "method": "—", "threshold": 0.05}
        )
        feature_rows.append(
            {
                "feature": column,
                "drift_score": entry["p_value"],
                "drifted": int(entry["p_value"] < entry["threshold"]),
                "method": entry["method"],
            }
        )

    target_result = {
        "column": TARGET_COL,
        "p_value": float(target["p_value"]) if target else None,
        "method": target["method"] if target else None,
        "drifted": int(
            target is not None and target["p_value"] < target["threshold"]
        ),
    }

    log.info(
        "Evidently: дрифт %.0f%% колонок, target drift=%s",
        100 * (drift_share or 0.0),
        "да" if target_result["drifted"] else "нет",
    )

    return {
        "drift_share": float(drift_share or 0.0),
        "dataset_drift": bool(dataset_drift or False),
        "features": feature_rows,
        "target": target_result,
        "report_file": report_name if save_report else None,
    }
