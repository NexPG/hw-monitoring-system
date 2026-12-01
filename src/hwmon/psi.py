"""Population Stability Index (PSI) для сравнения reference и текущего батча.

PSI — дополнительный (к p-value Evidently) показатель стабильности:
для числовых признаков считаем по децилям reference, для категориальных —
по долям категорий. Чем больше PSI, тем сильнее сдвиг распределения.

Ориентиры (учебные, не универсальный закон):
  PSI < 0.10  — заметного сдвига нет;
  0.10–0.25   — умеренный сдвиг;
  > 0.25      — сильный сдвиг, стоит разбираться.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

EPS = 1e-6


def _psi_from_counts(reference: pd.Series, current: pd.Series) -> float:
    categories = reference.index.union(current.index)
    p = reference.reindex(categories, fill_value=0.0).to_numpy(dtype=float)
    q = current.reindex(categories, fill_value=0.0).to_numpy(dtype=float)
    p = np.clip(p, EPS, None)
    q = np.clip(q, EPS, None)
    return float(np.sum((p - q) * np.log(p / q)))


def _numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
    if ref.empty or cur.empty:
        return 0.0

    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2 or ref.min() == ref.max():
        return 0.0
    edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))

    ref_counts = pd.cut(ref, bins=edges).value_counts(normalize=True, sort=False)
    cur_counts = pd.cut(cur, bins=edges).value_counts(normalize=True, sort=False)
    return _psi_from_counts(ref_counts, cur_counts)


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.astype("string").fillna("unknown")
    cur = current.astype("string").fillna("unknown")
    if ref.empty or cur.empty:
        return 0.0
    ref_counts = ref.value_counts(normalize=True)
    cur_counts = cur.value_counts(normalize=True)
    return _psi_from_counts(ref_counts, cur_counts)


def compute_psi(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Возвращает DataFrame с колонками feature и psi, отсортированный по PSI."""
    if features is None:
        features = [
            column
            for column in reference.columns
            if column in current.columns and column != "income"
        ]

    rows = []
    for column in features:
        if pd.api.types.is_numeric_dtype(reference[column]):
            value = _numeric_psi(reference[column], current[column])
        else:
            value = _categorical_psi(reference[column], current[column])
        rows.append({"feature": column, "psi": value})

    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
