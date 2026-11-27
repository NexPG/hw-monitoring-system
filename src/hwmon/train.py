"""Обучение CatBoost с подбором гиперпараметров через HalvingRandomSearchCV."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV

from . import data as data_module
from .config import (
    DP_DIFF_ALERT_THRESHOLD,
    DRIFT_SHARE_ALERT_THRESHOLD,
    F1_ALERT_THRESHOLD,
    MODEL_META_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COL,
    ensure_dirs,
)
from .model import CatBoostModel
from .store import save_run

log = logging.getLogger(__name__)


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def evaluate(model: CatBoostModel, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
    }


def build_search(cat_features, quick: bool = False) -> HalvingRandomSearchCV:
    estimator = CatBoostModel(
        iterations=400,
        depth=6,
        learning_rate=0.08,
        loss_function="Logloss",
        eval_metric="F1",
        random_seed=RANDOM_STATE,
        verbose=False,
        thread_count=-1,
        allow_writing_files=False,
        cat_features=cat_features,
    )

    param_distributions = {
        "depth": [4, 5, 6, 7, 8],
        "learning_rate": loguniform(0.02, 0.30),
        "l2_leaf_reg": loguniform(1.0, 20.0),
        "iterations": [250, 400, 700],
        "bagging_temperature": [0.0, 0.5, 1.0],
        "random_strength": [0.0, 0.5, 1.0],
    }

    return HalvingRandomSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        factor=3,
        resource="n_samples",
        min_resources=2000 if quick else 4000,
        max_resources=6000 if quick else 18000,
        n_candidates=4 if quick else 12,
        cv=3,
        scoring="f1",
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
    )


def _search_table(search: HalvingRandomSearchCV) -> list:
    results = pd.DataFrame(search.cv_results_)
    cols = [
        c
        for c in (
            "param_depth",
            "param_learning_rate",
            "param_l2_leaf_reg",
            "param_iterations",
            "param_bagging_temperature",
            "param_random_strength",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        )
        if c in results.columns
    ]
    table = results[cols].sort_values("rank_test_score").head(10)
    return json.loads(table.to_json(orient="records"))


def train(quick: bool = False) -> Dict[str, Any]:
    ensure_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    splits = data_module.prepare_data()
    train_df, ref_df = splits["train"], splits["reference"]
    X_train, y_train = train_df[data_module.FEATURE_COLS], train_df[TARGET_COL]
    X_ref, y_ref = ref_df[data_module.FEATURE_COLS], ref_df[TARGET_COL]

    cat_features = [data_module.FEATURE_COLS.index(c) for c in data_module.CAT_COLS]

    log.info(
        "Train: %d строк, reference: %d, positive rate=%.3f",
        len(train_df),
        len(ref_df),
        y_train.mean(),
    )
    log.info("Запускаю HalvingRandomSearchCV (quick=%s)…", quick)

    search = build_search(cat_features, quick=quick)
    search.fit(X_train, y_train)

    model: CatBoostModel = search.best_estimator_
    train_metrics = evaluate(model, X_train, y_train)
    reference_metrics = evaluate(model, X_ref, y_ref)

    model.save_model(str(MODEL_PATH))

    importance = {
        name: float(value)
        for name, value in zip(
            data_module.FEATURE_COLS, model.get_feature_importance()
        )
    }
    importance = dict(
        sorted(importance.items(), key=lambda item: item[1], reverse=True)
    )

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    meta: Dict[str, Any] = {
        "run_id": run_id,
        "created_at": now.isoformat(timespec="seconds"),
        "dataset": "Adult Income (OpenML adult v2 / UCI)",
        "model": "CatBoostClassifier",
        "target": TARGET_COL,
        "sensitive_feature": "sex",
        "row_counts": {
            "train": int(len(train_df)),
            "reference": int(len(ref_df)),
            "stream": int(len(splits["stream"])),
        },
        "positive_rate": {
            "train": float(y_train.mean()),
            "reference": float(y_ref.mean()),
        },
        "features": {
            "numeric": data_module.NUM_COLS,
            "categorical": data_module.CAT_COLS,
        },
        "best_params": search.best_params_,
        "search": {
            "strategy": "HalvingRandomSearchCV",
            "scoring": "f1",
            "cv": 3,
            "factor": 3,
            "n_candidates": 4 if quick else 12,
            "best_cv_f1": float(search.best_score_),
            "top_candidates": _search_table(search),
        },
        "metrics": {
            "train": train_metrics,
            "reference": reference_metrics,
        },
        "feature_importance": importance,
        "thresholds": {
            "f1": F1_ALERT_THRESHOLD,
            "drift_share": DRIFT_SHARE_ALERT_THRESHOLD,
            "dp_diff": DP_DIFF_ALERT_THRESHOLD,
        },
    }

    MODEL_META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    save_run(
        run_id=run_id,
        dataset=meta["dataset"],
        model=meta["model"],
        meta=meta,
    )

    log.info("Лучшие параметры: %s", search.best_params_)
    log.info("CV F1: %.4f", search.best_score_)
    log.info("Reference F1: %.4f | ROC AUC: %.4f", reference_metrics["f1"], reference_metrics["roc_auc"])
    log.info("Модель сохранена: %s", MODEL_PATH)
    log.info("Метаданные: %s", MODEL_META_PATH)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение CatBoost + подбор гиперпараметров")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Быстрый режим: меньше кандидатов и данных (для проверки пайплайна)",
    )
    args = parser.parse_args()
    train(quick=args.quick)


if __name__ == "__main__":
    main()
