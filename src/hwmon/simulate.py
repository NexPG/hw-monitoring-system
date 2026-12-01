"""Симуляция потока данных: дрифт, скоринг, Evidently, fairness, Prometheus."""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import data as data_module
from .config import (
    BATCH_DIR,
    BATCH_SIZE,
    MODEL_PATH,
    PHASES,
    PHASE_LABELS,
    RANDOM_STATE,
    TARGET_COL,
    ensure_dirs,
)
from .drift import analyze_drift, apply_drift
from .fairness import compute_fairness
from .prom_export import push_batch_metrics
from .store import (
    clear_batches,
    get_active_run,
    latest_batch,
    next_batch_id,
    save_batch,
)

log = logging.getLogger(__name__)


def load_model() -> CatBoostClassifier:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. Сначала запустите обучение: "
            "python -m hwmon.train"
        )
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    return model


def next_phase(run_id: str) -> str:
    last = latest_batch(run_id)
    if last is None:
        return "clean"
    index = PHASES.index(last["phase"]) if last["phase"] in PHASES else -1
    return PHASES[(index + 1) % len(PHASES)]


def score_batch(
    model: CatBoostClassifier, batch: pd.DataFrame
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    X = batch[data_module.FEATURE_COLS]
    y = batch[TARGET_COL].to_numpy()
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
    }
    return metrics, pred, proba


def make_batch(
    stream: pd.DataFrame,
    phase: str,
    batch_id: int,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Берёт случайный снимок потока и применяет к нему нужный дрифт."""
    rng = np.random.default_rng(RANDOM_STATE + batch_id * 17)
    replace = len(stream) < batch_size
    batch = stream.sample(
        n=min(batch_size, len(stream)) if not replace else batch_size,
        replace=replace,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)
    return apply_drift(batch, phase, rng=rng)


def run_batch(
    phase: Optional[str] = None,
    batch_size: int = BATCH_SIZE,
    push_metrics: bool = True,
    timestamp: Optional[datetime] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Полный цикл обработки одного батча. Возвращает сводку."""
    ensure_dirs()
    run = get_active_run()
    if run is None:
        raise RuntimeError(
            "Нет обученной модели в базе. Сначала выполните: python -m hwmon.train"
        )

    run_id = run["run_id"]
    reference = data_module.load_splits()["reference"]
    stream = data_module.load_splits()["stream"]

    if phase is None:
        phase = next_phase(run_id)
    if phase not in PHASES:
        raise ValueError(f"Неизвестная фаза {phase!r}. Допустимо: {PHASES}")

    batch_id = next_batch_id(run_id)
    batch = make_batch(stream, phase, batch_id, batch_size=batch_size)
    # Снимок батча нужен дашборду, чтобы показать распределения reference/current.
    batch.to_csv(BATCH_DIR / f"batch_{batch_id:03d}.csv", index=False)

    model = load_model()
    metrics, pred, _ = score_batch(model, batch)

    drift = analyze_drift(
        reference=reference,
        current=batch,
        batch_id=batch_id,
        phase=phase,
        save_report=save_report,
    )

    fairness = compute_fairness(
        y_true=batch[TARGET_COL],
        y_pred=pred,
        sensitive=batch["sex"],
    )

    report_file = drift.pop("report_file")
    created_at = (timestamp or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    row = {
        "batch_id": batch_id,
        "phase": phase,
        "created_at": created_at,
        "n_rows": int(len(batch)),
        "positive_rate": float(batch[TARGET_COL].mean()),
        **metrics,
        "drift_share": drift["drift_share"],
        "dataset_drift": int(drift["dataset_drift"]),
        "target_drift": int(drift["target"]["drifted"]),
        "target_drift_pvalue": drift["target"]["p_value"],
        "dp_diff": fairness["dp_diff"],
        "eo_diff": fairness["eo_diff"],
        "report_file": report_file,
    }

    save_batch(
        run_id=run_id,
        batch=row,
        feature_drift=drift["features"],
        fairness_groups=fairness["groups"],
    )

    pushed = (
        push_batch_metrics(
            row,
            fairness["groups"],
            reference_f1=run["meta"].get("metrics", {})
            .get("reference", {})
            .get("f1"),
        )
        if push_metrics
        else False
    )

    summary = {
        **row,
        "run_id": run_id,
        "phase_label": PHASE_LABELS[phase],
        "features": drift["features"],
        "fairness": fairness,
        "pushed_to_prometheus": pushed,
    }

    log.info(
        "Батч %d (%s): F1=%.3f, drift=%.0f%%, DP diff=%.3f",
        batch_id,
        phase,
        row["f1"],
        100 * row["drift_share"],
        row["dp_diff"],
    )
    return summary


def reset_simulation() -> None:
    run = get_active_run()
    if run is None:
        return
    clear_batches(run["run_id"])
    log.info("История батчей для run_id=%s очищена", run["run_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Симуляция потока данных и дрифта")
    parser.add_argument(
        "--phase",
        choices=PHASES + ("auto",),
        default="auto",
        help="Фаза дрифта; auto — циклически менять фазы",
    )
    parser.add_argument("--batches", type=int, default=1, help="Сколько батчей создать")
    parser.add_argument("--size", type=int, default=BATCH_SIZE, help="Размер батча")
    parser.add_argument(
        "--no-push", action="store_true", help="Не отправлять метрики в Pushgateway"
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=6.0,
        help="Пауза между батчами в секундах, чтобы Prometheus успел их скрейпить",
    )
    parser.add_argument(
        "--reset", action="store_true", help="Очистить историю батчей и выйти"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.reset:
        reset_simulation()
        return

    for index in range(args.batches):
        phase = None if args.phase == "auto" else args.phase
        run_batch(
            phase=phase,
            batch_size=args.size,
            push_metrics=not args.no_push,
        )
        if (
            not args.no_push
            and args.interval > 0
            and index < args.batches - 1
        ):
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
