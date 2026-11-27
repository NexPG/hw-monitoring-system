"""Экспорт метрик батча в Prometheus через Pushgateway."""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Optional

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from .config import (
    DP_DIFF_ALERT_THRESHOLD,
    DRIFT_SHARE_ALERT_THRESHOLD,
    F1_ALERT_THRESHOLD,
    PHASES,
    PUSHGATEWAY_URL,
)

log = logging.getLogger(__name__)

JOB_NAME = "hw-monitoring"


def push_batch_metrics(
    batch: Dict[str, Any],
    groups: Iterable[Dict[str, Any]],
    gateway_url: str = PUSHGATEWAY_URL,
    reference_f1: Optional[float] = None,
) -> bool:
    """Публикует метрики последнего батча.

    Pushgateway хранит последнее значение для каждой метрики, Prometheus
    скрейпит его и сохраняет временной ряд. Ошибка экспорта не должна
    ломать симуляцию, поэтому возвращаем False вместо исключения.
    """
    registry = CollectorRegistry()

    gauges = {
        "f1": Gauge("hwm_f1", "F1-score модели на батче", registry=registry),
        "precision": Gauge("hwm_precision", "Precision на батче", registry=registry),
        "recall": Gauge("hwm_recall", "Recall на батче", registry=registry),
        "roc_auc": Gauge("hwm_roc_auc", "ROC AUC на батче", registry=registry),
        "accuracy": Gauge("hwm_accuracy", "Accuracy на батче", registry=registry),
        "drift_share": Gauge(
            "hwm_drift_share", "Доля признаков с обнаруженным дрифтом", registry=registry
        ),
        "dataset_drift": Gauge(
            "hwm_dataset_drift", "Флаг дрифта датасета (1 = дрифт)", registry=registry
        ),
        "target_drift": Gauge(
            "hwm_target_drift", "Флаг дрифта таргета (1 = дрифт)", registry=registry
        ),
        "target_drift_pvalue": Gauge(
            "hwm_target_drift_pvalue", "p-value дрифта таргета", registry=registry
        ),
        "positive_rate": Gauge(
            "hwm_target_positive_rate", "Доля положительного класса в батче", registry=registry
        ),
        "dp_diff": Gauge(
            "hwm_dp_diff", "Разрыв demographic parity по sex", registry=registry
        ),
        "eo_diff": Gauge(
            "hwm_eo_diff", "Разрыв equalized odds по sex", registry=registry
        ),
        "batch_id": Gauge("hwm_batch_id", "Номер последнего батча", registry=registry),
        "n_rows": Gauge("hwm_batch_rows", "Размер последнего батча", registry=registry),
        "phase_id": Gauge(
            "hwm_phase_id",
            "Фаза батча: 0 clean, 1 age_shift, 2 label_shift, 3 combined",
            registry=registry,
        ),
        "alert_f1": Gauge(
            "hwm_alert_f1", "Триггер падения F1 (1 = сработал)", registry=registry
        ),
        "alert_drift": Gauge(
            "hwm_alert_drift", "Триггер дрифта (1 = сработал)", registry=registry
        ),
        "alert_fairness": Gauge(
            "hwm_alert_fairness", "Триггер fairness (1 = сработал)", registry=registry
        ),
    }

    gauges["f1"].set(float(batch["f1"]))
    gauges["precision"].set(float(batch["precision"]))
    gauges["recall"].set(float(batch["recall"]))
    gauges["roc_auc"].set(float(batch["roc_auc"]))
    gauges["accuracy"].set(float(batch["accuracy"]))
    gauges["drift_share"].set(float(batch["drift_share"]))
    gauges["dataset_drift"].set(float(batch["dataset_drift"]))
    gauges["target_drift"].set(float(batch.get("target_drift", 0)))
    p_value = batch.get("target_drift_pvalue")
    gauges["target_drift_pvalue"].set(float(p_value) if p_value is not None else 1.0)
    gauges["positive_rate"].set(float(batch["positive_rate"]))
    gauges["dp_diff"].set(float(batch["dp_diff"]))
    gauges["eo_diff"].set(float(batch["eo_diff"]))
    gauges["batch_id"].set(float(batch["batch_id"]))
    gauges["n_rows"].set(float(batch["n_rows"]))
    gauges["phase_id"].set(float(PHASES.index(batch["phase"])))
    gauges["alert_f1"].set(float(batch["f1"] < F1_ALERT_THRESHOLD))
    gauges["alert_drift"].set(float(batch["drift_share"] > DRIFT_SHARE_ALERT_THRESHOLD))
    gauges["alert_fairness"].set(float(batch["dp_diff"] > DP_DIFF_ALERT_THRESHOLD))

    if reference_f1 is not None:
        reference = Gauge(
            "hwm_reference_f1", "F1 на reference-наборе", registry=registry
        )
        gap = Gauge(
            "hwm_f1_gap", "Падение F1 относительно reference", registry=registry
        )
        reference.set(float(reference_f1))
        gap.set(float(reference_f1) - float(batch["f1"]))

    f1_by_sex = Gauge(
        "hwm_f1_by_sex",
        "F1-score по группам защищённого признака",
        ["sex"],
        registry=registry,
    )
    for group in groups:
        f1_by_sex.labels(sex=str(group["sex"])).set(float(group["f1"]))

    try:
        push_to_gateway(gateway_url, job=JOB_NAME, registry=registry)
        log.info("Метрики отправлены в Pushgateway: %s", gateway_url)
        return True
    except Exception as exc:  # pragma: no cover - зависит от запущенного Docker
        log.warning(
            "Не удалось отправить метрики в %s (%s). "
            "Дашборд продолжит работать, Grafana будет пустой.",
            gateway_url,
            exc,
        )
        return False
