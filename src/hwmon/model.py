"""Sklearn-совместимая обёртка над CatBoostClassifier.

Свежие версии scikit-learn при клонировании требуют, чтобы конструктор
не подменял объекты параметров. CatBoost пересоздаёт список ``cat_features``
внутри ``get_params``, из-за чего ``clone()`` падает. Обёртка хранит
параметры как обычные атрибуты, а сам CatBoost создаёт только в ``fit``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class CatBoostModel(ClassifierMixin, BaseEstimator):
    """Минимальная обёртка для использования CatBoost в sklearn-search."""

    def __init__(
        self,
        iterations: int = 400,
        depth: int = 6,
        learning_rate: float = 0.08,
        l2_leaf_reg: float = 3.0,
        bagging_temperature: float = 1.0,
        random_strength: float = 1.0,
        cat_features: Optional[Sequence[int]] = None,
        random_seed: int = 42,
        thread_count: int = -1,
        loss_function: str = "Logloss",
        eval_metric: str = "F1",
        verbose: bool = False,
        allow_writing_files: bool = False,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.bagging_temperature = bagging_temperature
        self.random_strength = random_strength
        self.cat_features = cat_features
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.loss_function = loss_function
        self.eval_metric = eval_metric
        self.verbose = verbose
        self.allow_writing_files = allow_writing_files

    def _build(self) -> CatBoostClassifier:
        return CatBoostClassifier(
            iterations=int(self.iterations),
            depth=int(self.depth),
            learning_rate=float(self.learning_rate),
            l2_leaf_reg=float(self.l2_leaf_reg),
            bagging_temperature=float(self.bagging_temperature),
            random_strength=float(self.random_strength),
            cat_features=list(self.cat_features) if self.cat_features is not None else None,
            random_seed=int(self.random_seed),
            thread_count=int(self.thread_count),
            loss_function=self.loss_function,
            eval_metric=self.eval_metric,
            verbose=bool(self.verbose),
            allow_writing_files=bool(self.allow_writing_files),
            # Настройки ради скорости учебного пайплайна: качество почти
            # не меняется, а обучение идёт заметно быстрее.
            boosting_type="Plain",
            border_count=64,
            max_ctr_complexity=1,
        )

    def fit(self, X, y, **fit_params) -> "CatBoostModel":
        self.model_ = self._build()
        self.model_.fit(X, y, **fit_params)
        self.classes_ = np.asarray(self.model_.classes_)
        self.n_features_in_ = int(X.shape[1])
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(X).ravel()

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(X)

    def get_feature_importance(self) -> np.ndarray:
        return self.model_.get_feature_importance()

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.get_feature_importance()

    def save_model(self, path: str) -> None:
        self.model_.save_model(path)
