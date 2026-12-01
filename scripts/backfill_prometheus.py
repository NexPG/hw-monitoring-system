r"""Строит OpenMetrics и TSDB-блоки Prometheus по истории батчей.

Запуск:
    python scripts/backfill_prometheus.py --build

Перед запуском остановите Prometheus:
    docker compose stop prometheus

После сборки:
    docker compose up -d prometheus
    .\.venv\Scripts\python.exe -m hwmon.demo_history --push-only
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hwmon.config import (  # noqa: E402
    DP_DIFF_ALERT_THRESHOLD,
    DRIFT_SHARE_ALERT_THRESHOLD,
    F1_ALERT_THRESHOLD,
    PHASES,
)
from hwmon.store import fetch_batches, fetch_fairness, get_active_run  # noqa: E402

OUT = ROOT / "monitoring" / "prometheus-data"
METRICS_FILE = OUT / "metrics.openmetrics"


def _add(samples: dict, metric: str, value: float, timestamp_ms: int, labels: str = "") -> None:
    if labels:
        labels = labels.replace("{", '{job="hw-monitoring",', 1)
    else:
        labels = '{job="hw-monitoring"}'
    name = f"{metric}{labels}"
    samples[metric].append(f"{name} {value:.12g} {timestamp_ms}")


def generate() -> int:
    run = get_active_run()
    if run is None:
        raise RuntimeError("Нет активного run")
    batches = fetch_batches(run["run_id"])
    if not batches:
        raise RuntimeError("В истории нет батчей")

    reference_f1 = run["meta"].get("metrics", {}).get("reference", {}).get("f1")
    samples = defaultdict(list)

    for batch in batches:
        timestamp = int(datetime.fromisoformat(batch["created_at"]).timestamp())
        groups = fetch_fairness(run["run_id"], batch["batch_id"])
        p_value = batch.get("target_drift_pvalue")
        values = {
            "hwm_f1": batch["f1"],
            "hwm_precision": batch["precision"],
            "hwm_recall": batch["recall"],
            "hwm_roc_auc": batch["roc_auc"],
            "hwm_accuracy": batch["accuracy"],
            "hwm_drift_share": batch["drift_share"],
            "hwm_dataset_drift": batch["dataset_drift"],
            "hwm_target_drift": batch["target_drift"],
            "hwm_target_drift_pvalue": p_value if p_value is not None else 1.0,
            "hwm_target_positive_rate": batch["positive_rate"],
            "hwm_dp_diff": batch["dp_diff"],
            "hwm_eo_diff": batch["eo_diff"],
            "hwm_batch_id": batch["batch_id"],
            "hwm_batch_rows": batch["n_rows"],
            "hwm_phase_id": PHASES.index(batch["phase"]),
            "hwm_alert_f1": float(batch["f1"] < F1_ALERT_THRESHOLD),
            "hwm_alert_drift": float(batch["drift_share"] > DRIFT_SHARE_ALERT_THRESHOLD),
            "hwm_alert_fairness": float(batch["dp_diff"] > DP_DIFF_ALERT_THRESHOLD),
        }
        for metric, value in values.items():
            _add(samples, metric, float(value), timestamp)

        if reference_f1 is not None:
            _add(samples, "hwm_reference_f1", float(reference_f1), timestamp)
            _add(samples, "hwm_f1_gap", float(reference_f1) - float(batch["f1"]), timestamp)

        for group in groups:
            _add(
                samples,
                "hwm_f1_by_sex",
                float(group["f1"]),
                timestamp,
                labels=f'{{sex="{group["sex"]}"}}',
            )

    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for metric in sorted(samples):
        lines.append(f"# TYPE {metric} gauge")
        lines.extend(samples[metric])
    lines.append("# EOF")
    with METRICS_FILE.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"written {METRICS_FILE} ({len(batches)} batches)")
    return len(batches)


def build() -> None:
    if not METRICS_FILE.exists():
        raise FileNotFoundError("Сначала сгенерируйте метрики")
    mount = str(OUT.resolve()).replace("\\", "/")
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{mount}:/data",
        "--entrypoint",
        "promtool",
        "prom/prometheus:latest",
        "tsdb",
        "create-blocks-from",
        "openmetrics",
        "/data/metrics.openmetrics",
        "/data",
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print("blocks created in", OUT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Prometheus из SQLite")
    parser.add_argument("--build", action="store_true", help="Создать TSDB-блоки через promtool")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Очистить monitoring/prometheus-data перед сборкой (Prometheus должен быть остановлен)",
    )
    args = parser.parse_args()
    if args.clean:
        if OUT.exists():
            shutil.rmtree(OUT)
    generate()
    if args.build:
        build()


if __name__ == "__main__":
    main()
