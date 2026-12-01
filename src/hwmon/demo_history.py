"""Генерирует длинную демонстрационную историю мониторинга.

30 ежедневных батчей с несколькими эпизодами дрифта — чтобы графики
выглядели как реальная работа сервиса, а не как «включили только что».

Запуск:
    python -m hwmon.demo_history
    python -m hwmon.demo_history --days 45
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone

from .config import REPORT_DIR, ensure_dirs
from .prom_export import push_batch_metrics
from .simulate import reset_simulation, run_batch
from .store import fetch_fairness, get_active_run, latest_batch

log = logging.getLogger(__name__)


def schedule_for(days: int) -> list[str]:
    """События в исторической ленте: несколько эпизодов, а не один."""
    phases = ["clean"] * days
    events = {
        5: "age_shift",
        11: "label_shift",
        12: "combined",
        19: "age_shift",
        20: "label_shift",
        21: "combined",
        28: "label_shift",
        29: "combined",
    }
    for index, phase in events.items():
        if index < days:
            phases[index] = phase
    return phases


def generate(days: int, batch_size: int, save_reports: bool = True) -> None:
    ensure_dirs()
    run = get_active_run()
    if run is None:
        raise RuntimeError("Сначала обучите модель: python -m hwmon.train")

    reset_simulation()
    if save_reports:
        for path in REPORT_DIR.glob("drift_batch_*.html"):
            path.unlink(missing_ok=True)

    end = datetime.now(timezone.utc) - timedelta(hours=1)
    start = end - timedelta(days=days - 1)
    phases = schedule_for(days)
    summaries = []

    for index, phase in enumerate(phases):
        timestamp = start + timedelta(days=index)
        summary = run_batch(
            phase=phase,
            batch_size=batch_size,
            push_metrics=False,
            timestamp=timestamp,
            save_report=save_reports and phase != "clean",
        )
        summaries.append(summary)
        log.info(
            "history %02d/%02d · %s · %s · F1=%.3f · drift=%.0f%%",
            index + 1,
            days,
            timestamp.strftime("%d.%m"),
            phase,
            summary["f1"],
            100 * summary["drift_share"],
        )

    log.info("История готова: %d батчей, %s … %s", days, start.date(), end.date())
    log.info("Финальный батч: %s, F1=%.3f", summaries[-1]["phase"], summaries[-1]["f1"])


def push_latest() -> None:
    run = get_active_run()
    if run is None:
        raise RuntimeError("Нет активного run")
    batch = latest_batch(run["run_id"])
    if batch is None:
        raise RuntimeError("В истории нет батчей")
    groups = fetch_fairness(run["run_id"], batch["batch_id"])
    reference_f1 = run["meta"].get("metrics", {}).get("reference", {}).get("f1")
    ok = push_batch_metrics(batch, groups, reference_f1=reference_f1)
    log.info("Push latest batch %s: %s", batch["batch_id"], ok)


def main() -> None:
    parser = argparse.ArgumentParser(description="Длинная демо-история мониторинга")
    parser.add_argument("--days", type=int, default=30, help="Сколько дней истории")
    parser.add_argument("--size", type=int, default=2500, help="Размер батча")
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="Не сохранять HTML-отчёты для событий (быстрее и меньше диска)",
    )
    parser.add_argument(
        "--push-only",
        action="store_true",
        help="Только отправить последний батч в Pushgateway",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.push_only:
        push_latest()
    else:
        generate(args.days, args.size, save_reports=not args.no_reports)


if __name__ == "__main__":
    main()
