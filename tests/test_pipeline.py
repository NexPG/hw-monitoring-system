"""Unit-тесты на симуляцию дрифта, fairness и хранилище."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hwmon.drift import apply_drift
from hwmon.fairness import compute_fairness
from hwmon.model import CatBoostModel
from hwmon.psi import compute_psi
from hwmon.store import (
    clear_batches,
    fetch_batches,
    fetch_fairness,
    fetch_feature_drift,
    get_active_run,
    save_batch,
    save_run,
)


def make_batch(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 60, n),
            "income": rng.integers(0, 2, n),
            "sex": rng.choice(["Male", "Female"], n),
        }
    )


def test_age_shift_adds_five_years():
    batch = make_batch()
    shifted = apply_drift(batch, "age_shift")
    assert (shifted["age"] - batch["age"]).between(4, 6).all()
    assert shifted["age"].max() <= 90


def test_clean_phase_does_not_change_data():
    batch = make_batch()
    result = apply_drift(batch, "clean")
    pd.testing.assert_frame_equal(batch, result)


def test_label_shift_changes_positive_rate():
    batch = make_batch(1000)
    shifted = apply_drift(batch, "label_shift")
    assert abs(shifted["income"].mean() - 0.05) < 0.02
    assert len(shifted) == len(batch)


def test_fairness_groups_and_gaps():
    y_true = pd.Series([1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = pd.Series([1, 0, 0, 0, 1, 0, 0, 0])
    sex = pd.Series(["Male"] * 4 + ["Female"] * 4)
    result = compute_fairness(y_true, y_pred, sex)
    assert set(group["sex"] for group in result["groups"]) == {"Male", "Female"}
    assert 0.0 <= result["dp_diff"] <= 1.0
    assert 0.0 <= result["eo_diff"] <= 1.0


def test_psi_detects_shift_and_zero_for_same_data():
    rng = np.random.default_rng(3)
    reference = pd.DataFrame(
        {
            "age": rng.normal(40, 7, 1000),
            "sex": rng.choice(["Male", "Female"], 1000),
        }
    )
    same = reference.copy()
    shifted = reference.copy()
    shifted["age"] = shifted["age"] + 10

    same_psi = compute_psi(reference, same).set_index("feature")["psi"]
    shifted_psi = compute_psi(reference, shifted).set_index("feature")["psi"]

    assert same_psi["age"] < 1e-3
    assert shifted_psi["age"] > 0.1


def test_wrapper_is_cloneable():
    from sklearn.base import clone

    model = CatBoostModel(cat_features=[0, 1], depth=4, iterations=50)
    cloned = clone(model)
    assert cloned.get_params()["cat_features"] == [0, 1]
    assert cloned.get_params()["depth"] == 4


def test_store_roundtrip(tmp_path: Path):
    db = tmp_path / "test.db"
    save_run("run-1", "dataset", "model", {"created_at": "2026-01-01T00:00:00+00:00"}, db_path=db)
    run = get_active_run(db_path=db)
    assert run is not None and run["run_id"] == "run-1"

    save_batch(
        run_id="run-1",
        batch={
            "batch_id": 0,
            "phase": "clean",
            "n_rows": 10,
            "positive_rate": 0.5,
            "f1": 0.7,
            "precision": 0.7,
            "recall": 0.7,
            "roc_auc": 0.8,
            "accuracy": 0.75,
            "drift_share": 0.0,
            "dataset_drift": 0,
            "dp_diff": 0.1,
            "eo_diff": 0.1,
            "report_file": "report.html",
        },
        feature_drift=[{"feature": "age", "drift_score": 0.01, "drifted": 0, "method": "K-S"}],
        fairness_groups=[
            {
                "sex": "Female",
                "n": 5,
                "selection_rate": 0.2,
                "tpr": 0.5,
                "fpr": 0.1,
                "precision": 0.6,
                "recall": 0.5,
                "f1": 0.55,
            }
        ],
        db_path=db,
    )

    batches = fetch_batches("run-1", db_path=db)
    assert len(batches) == 1 and batches[0]["f1"] == 0.7
    assert fetch_feature_drift("run-1", 0, db_path=db)[0]["feature"] == "age"
    assert fetch_fairness("run-1", 0, db_path=db)[0]["sex"] == "Female"

    clear_batches("run-1", db_path=db)
    assert fetch_batches("run-1", db_path=db) == []
