"""Fairness-метрики по защищённому признаку (sex)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import f1_score, precision_score, recall_score


def _f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def _precision(y_true, y_pred) -> float:
    return float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))


def _recall(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))


def compute_fairness(
    y_true: pd.Series,
    y_pred: pd.Series,
    sensitive: pd.Series,
) -> Dict[str, Any]:
    """Считает метрики по группам и разрывы demographic parity / equalized odds.

    Возвращает словарь:
      {
        "dp_diff": float,
        "eo_diff": float,
        "groups": [{"sex": ..., "n": ..., "selection_rate": ..., ...}, ...]
      }
    """
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_pred = pd.Series(y_pred).reset_index(drop=True)
    sensitive = pd.Series(sensitive).reset_index(drop=True)

    metrics = {
        "selection_rate": lambda yt, yp: float(pd.Series(yp).mean()),
        "tpr": lambda yt, yp: _recall(yt, yp),
        "fpr": lambda yt, yp: float(
            ((pd.Series(yp) == 1) & (pd.Series(yt) == 0)).sum()
            / max(int((pd.Series(yt) == 0).sum()), 1)
        ),
        "precision": _precision,
        "recall": _recall,
        "f1": _f1,
    }

    frame = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    by_group = frame.by_group.reset_index()
    sensitive_name = by_group.columns[0]
    groups = []
    for _, row in by_group.iterrows():
        group_value = row[sensitive_name]
        groups.append(
            {
                "sex": str(group_value),
                "n": int((sensitive == group_value).sum()),
                "selection_rate": float(row["selection_rate"]),
                "tpr": float(row["tpr"]),
                "fpr": float(row["fpr"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
            }
        )

    return {
        "dp_diff": float(
            demographic_parity_difference(
                y_true, y_pred, sensitive_features=sensitive
            )
        ),
        "eo_diff": float(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
        ),
        "groups": groups,
    }
