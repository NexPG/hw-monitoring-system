"""Streamlit-дашборд системы мониторинга.

Рассчитан на показ «как это работает»: reference vs current, дрифт,
fairness, триггеры алертов и живые статусы Prometheus.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hwmon import data as data_module  # noqa: E402
from hwmon import store  # noqa: E402
from hwmon.config import (  # noqa: E402
    BATCH_DIR,
    DP_DIFF_ALERT_THRESHOLD,
    DRIFT_SHARE_ALERT_THRESHOLD,
    F1_ALERT_THRESHOLD,
    GRAFANA_URL,
    PHASES,
    PHASE_LABELS,
    PROMETHEUS_URL,
    REPORT_DIR,
    TARGET_COL,
)
from hwmon.psi import compute_psi  # noqa: E402
from hwmon.simulate import reset_simulation, run_batch  # noqa: E402

st.set_page_config(
    page_title="Мониторинг ML — Adult Income",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }
      h1, h2, h3 { letter-spacing: -0.02em; }
      .hwm-run-badge {
        display: inline-block; padding: 4px 10px; border-radius: 999px;
        background: #eff6ff; color: #1d4ed8; font-size: 12px;
        font-weight: 600; margin-right: 6px; margin-bottom: 4px;
      }
      .hwm-phase {
        flex: 1; min-width: 130px; border-radius: 12px; padding: 10px 12px;
        color: white; opacity: .62; border: 2px solid transparent;
      }
      .hwm-phase.active { opacity: 1; border-color: #111827; }
      .hwm-phase .name { font-size: 12px; font-weight: 600; }
      .hwm-phase .f1 { font-size: 20px; font-weight: 750; line-height: 1.1; }
      .hwm-alert {
        border-radius: 12px; padding: 12px 16px; margin: 10px 0 14px 0;
        font-size: 14px; border: 1px solid #fecaca; background: #fef2f2; color: #991b1b;
      }
      .hwm-ok {
        border-radius: 12px; padding: 12px 16px; margin: 10px 0 14px 0;
        font-size: 14px; border: 1px solid #bbf7d0; background: #f0fdf4; color: #166534;
      }
      .hwm-section { font-size: 13px; font-weight: 700; color: #6b7280;
        text-transform: uppercase; letter-spacing: .06em; margin: 6px 0 2px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

PHASE_COLORS = {
    "clean": "#16a34a",
    "age_shift": "#f59e0b",
    "label_shift": "#dc2626",
    "combined": "#7c3aed",
}


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------
@st.cache_data(ttl=2, show_spinner=False)
def load_data() -> Dict[str, Any]:
    run = store.get_active_run()
    if run is None:
        return {"run": None, "batches": [], "latest": None, "drift": [], "fairness": []}
    batches = store.fetch_batches(run["run_id"])
    latest = batches[-1] if batches else None
    drift = store.fetch_feature_drift(run["run_id"], latest["batch_id"]) if latest else []
    fairness = store.fetch_fairness(run["run_id"], latest["batch_id"]) if latest else []
    return {
        "run": run,
        "batches": batches,
        "latest": latest,
        "drift": drift,
        "fairness": fairness,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_reference() -> pd.DataFrame:
    return data_module.load_splits()["reference"]


@st.cache_data(ttl=3600, show_spinner=False)
def load_batch_snapshot(batch_id: int) -> Optional[pd.DataFrame]:
    path = BATCH_DIR / f"batch_{batch_id:03d}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=5, show_spinner=False)
def fetch_prom_alerts() -> Dict[str, Any]:
    try:
        response = requests.get(f"{PROMETHEUS_URL}/api/v1/alerts", timeout=1.5)
        response.raise_for_status()
        alerts = response.json().get("data", {}).get("alerts", [])
        return {
            item["labels"].get("alertname"): item
            for item in alerts
            if item.get("labels")
        }
    except Exception as exc:  # noqa: BLE001 - UI должен работать и без Prometheus
        return {"_error": str(exc)}


# ---------------------------------------------------------------------------
# Помощники
# ---------------------------------------------------------------------------
def fmt(value: Optional[float], digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def phase_label(phase: str) -> str:
    return PHASE_LABELS.get(phase, phase)


def chart_layout(
    fig: go.Figure,
    title: str,
    height: int = 330,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 10, "r": 15, "t": 55, "b": 55 if show_legend else 20},
        title={
            "text": title,
            "x": 0,
            "xanchor": "left",
            "font": {"size": 15, "color": "#111827"},
        },
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.2,
            "x": 0,
            "font": {"size": 11},
        },
        showlegend=show_legend,
        hovermode="x unified",
        font={"family": "Segoe UI, sans-serif", "color": "#374151"},
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#eef2f7", zeroline=False)
    return fig


def add_drift_bands(fig: go.Figure, df: pd.DataFrame) -> None:
    for _, row in df[df["phase"].isin(["label_shift", "combined"])].iterrows():
        if "created_at" in df.columns:
            timestamp = pd.to_datetime(row["created_at"])
            x0 = timestamp - pd.Timedelta(hours=12)
            x1 = timestamp + pd.Timedelta(hours=12)
        else:
            x0 = row["batch_id"] - 0.42
            x1 = row["batch_id"] + 0.42
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="#fee2e2",
            opacity=0.5,
            layer="below",
            line_width=0,
        )


def kpi_card(label: str, value: str, sub: str, status: str = "neutral") -> None:
    palette = {
        "ok": ("#16a34a", "#f0fdf4"),
        "bad": ("#dc2626", "#fef2f2"),
        "warn": ("#d97706", "#fffbeb"),
        "neutral": ("#2563eb", "#eff6ff"),
    }
    accent, background = palette.get(status, palette["neutral"])
    st.markdown(
        f"""
        <div style="border:1px solid #e5e7eb;border-top:4px solid {accent};
                    border-radius:14px;padding:13px 15px;background:{background};
                    min-height:112px;box-shadow:0 1px 2px rgba(16,24,40,.05);">
          <div style="font-size:11px;letter-spacing:.06em;text-transform:uppercase;
                      color:#6b7280;font-weight:700;">{label}</div>
          <div style="font-size:29px;font-weight:750;color:#111827;
                      line-height:1.2;margin-top:3px;">{value}</div>
          <div style="font-size:12px;color:#6b7280;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_phase_timeline(df: pd.DataFrame, latest_id: int) -> None:
    chips = []
    for _, row in df.tail(8).iterrows():
        active = "active" if int(row["batch_id"]) == int(latest_id) else ""
        chips.append(
            f'<div class="hwm-phase {active}" style="background:{PHASE_COLORS.get(row["phase"], "#64748b")};">'
            f'<div class="name">#{int(row["batch_id"])} · {phase_label(row["phase"])}</div>'
            f'<div class="f1">F1 {row["f1"]:.3f}</div></div>'
        )
    st.markdown(
        '<div style="display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 10px 0;">'
        + "".join(chips)
        + "</div>",
        unsafe_allow_html=True,
    )


def make_quality_figure(df: pd.DataFrame, f1_threshold: float, reference_f1: Optional[float]) -> go.Figure:
    fig = go.Figure()
    add_drift_bands(fig, df)
    custom = df[["batch_id", "phase"]].copy()
    custom["phase"] = custom["phase"].map(phase_label)
    custom = custom.to_numpy()
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["f1"],
            mode="lines+markers",
            name="F1",
            line={"color": "#2563eb", "width": 2.5},
            marker={
                "size": 9,
                "color": [PHASE_COLORS.get(p, "#64748b") for p in df["phase"]],
                "line": {"width": 1.2, "color": "white"},
            },
            customdata=custom,
            hovertemplate="%{x|%d.%m} · батч %{customdata[0]} · %{customdata[1]}<br>F1: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["roc_auc"],
            mode="lines+markers",
            name="ROC AUC",
            line={"color": "#0f766e", "width": 1.8},
            marker={"size": 6, "color": "#0f766e"},
            hovertemplate="%{x|%d.%m}<br>ROC AUC: %{y:.3f}<extra></extra>",
        )
    )
    if reference_f1 is not None:
        fig.add_hline(
            y=reference_f1,
            line_dash="dot",
            line_color="#64748b",
            annotation_text=f"Reference F1 {reference_f1:.3f}",
            annotation_position="top left",
            annotation_font_color="#475569",
        )
    fig.add_hline(
        y=f1_threshold,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Порог F1 {f1_threshold:.2f}",
        annotation_position="bottom left",
        annotation_font_color="#b91c1c",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".2f")
    fig.update_xaxes(tickformat="%d.%m")
    return chart_layout(fig, "Качество по батчам: красная зона — дрифт таргета", 360)


def make_drift_figure(df: pd.DataFrame, drift_threshold: float) -> go.Figure:
    fig = go.Figure()
    add_drift_bands(fig, df)
    custom = df[["batch_id", "phase"]].copy()
    custom["phase"] = custom["phase"].map(phase_label)
    custom = custom.to_numpy()
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["drift_share"],
            mode="lines+markers",
            name="Доля дрифта",
            line={"color": "#dc2626", "width": 2.2, "shape": "linear"},
            marker={
                "size": 7,
                "color": [PHASE_COLORS.get(p, "#64748b") for p in df["phase"]],
                "line": {"width": 1, "color": "white"},
            },
            fill="tozeroy",
            fillcolor="rgba(220, 38, 38, 0.08)",
            customdata=custom,
            hovertemplate="%{x|%d.%m} · батч %{customdata[0]} · %{customdata[1]}<br>дрифт: %{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=drift_threshold,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Порог {drift_threshold:.0%}",
        annotation_position="top left",
        annotation_font_color="#b91c1c",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(tickformat="%d.%m")
    return chart_layout(fig, "Доля признаков с дрифтом (Evidently)", 360, show_legend=False)


def make_positive_rate_figure(df: pd.DataFrame, reference_rate: Optional[float]) -> go.Figure:
    fig = go.Figure()
    add_drift_bands(fig, df)
    custom = df[["batch_id", "phase"]].copy()
    custom["phase"] = custom["phase"].map(phase_label)
    custom = custom.to_numpy()
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["positive_rate"],
            mode="lines+markers",
            name="Positive rate",
            line={"color": "#7c3aed", "width": 2.5},
            marker={
                "size": 8,
                "color": [PHASE_COLORS.get(p, "#64748b") for p in df["phase"]],
                "line": {"width": 1.2, "color": "white"},
            },
            customdata=custom,
            hovertemplate="%{x|%d.%m} · батч %{customdata[0]} · %{customdata[1]}<br>positive rate: %{y:.1%}<extra></extra>",
        )
    )
    if reference_rate is not None:
        fig.add_hline(
            y=reference_rate,
            line_dash="dash",
            line_color="#6b7280",
            annotation_text=f"Reference {reference_rate:.1%}",
            annotation_position="top left",
        )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(tickformat="%d.%m")
    return chart_layout(fig, "Сдвиг таргета: доля positive", 330)


def make_psi_figure(psi_df: pd.DataFrame) -> go.Figure:
    top = psi_df.head(5).iloc[::-1].copy()
    colors = [
        "#dc2626" if value >= 0.25 else "#f59e0b" if value >= 0.10 else "#16a34a"
        for value in top["psi"]
    ]
    fig = go.Figure(
        go.Bar(
            x=top["psi"],
            y=top["feature"],
            orientation="h",
            marker_color=colors,
            text=top["psi"].map(lambda value: f"{value:.3f}"),
            textposition="outside",
        )
    )
    fig.add_vline(
        x=0.10,
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text="0.10",
        annotation_position="top",
    )
    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="0.25",
        annotation_position="top",
    )
    upper = max(0.30, float(top["psi"].max()) * 1.18)
    fig.update_xaxes(title_text="PSI (больше = сильнее сдвиг)", range=[0, upper])
    return chart_layout(fig, "Top-5 PSI: стабильность признаков", 320, show_legend=False)


def make_gauge(
    value: float,
    title: str,
    threshold: float,
    invert: bool = False,
) -> go.Figure:
    if invert:
        steps = [
            {"range": [0, threshold], "color": "#dcfce7"},
            {"range": [threshold, 1], "color": "#fee2e2"},
        ]
        bar_color = "#16a34a" if value <= threshold else "#dc2626"
    else:
        steps = [
            {"range": [0, threshold], "color": "#fee2e2"},
            {"range": [threshold, 1], "color": "#dcfce7"},
        ]
        bar_color = "#dc2626" if value < threshold else "#16a34a"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ".1%", "font": {"size": 28}},
            gauge={
                "axis": {"range": [0, 1], "tickformat": ".0%", "tickfont": {"size": 9}},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": steps,
                "threshold": {
                    "line": {"color": "#111827", "width": 2},
                    "thickness": 0.85,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=190,
        margin={"l": 18, "r": 18, "t": 45, "b": 5},
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 14}},
        font={"family": "Segoe UI, sans-serif"},
    )
    return fig


def make_age_histogram(reference: pd.DataFrame, current: pd.DataFrame) -> go.Figure:
    ref = reference["age"].dropna()
    cur = current["age"].dropna()
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=ref,
            name="Reference",
            opacity=0.55,
            marker_color="#94a3b8",
            nbinsx=35,
            histnorm="probability density",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=cur,
            name="Текущий батч",
            opacity=0.6,
            marker_color="#dc2626",
            nbinsx=35,
            histnorm="probability density",
        )
    )
    fig.add_vline(x=float(ref.mean()), line_dash="dash", line_color="#64748b")
    fig.add_vline(x=float(cur.mean()), line_dash="dash", line_color="#dc2626")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="age")
    fig.update_yaxes(title_text="Плотность")
    delta = float(cur.mean()) - float(ref.mean())
    return chart_layout(
        fig,
        f"Возраст: reference {ref.mean():.1f} → текущий {cur.mean():.1f} ({delta:+.1f})",
        340,
    )


def make_target_share(reference: pd.DataFrame, current: pd.DataFrame) -> go.Figure:
    ref_rate = float(reference[TARGET_COL].mean())
    cur_rate = float(current[TARGET_COL].mean())
    fig = go.Figure(
        go.Bar(
            x=["Reference", "Текущий батч"],
            y=[ref_rate, cur_rate],
            marker_color=["#94a3b8", "#dc2626"],
            text=[f"{ref_rate:.1%}", f"{cur_rate:.1%}"],
            textposition="outside",
            width=0.45,
        )
    )
    fig.update_yaxes(range=[0, max(ref_rate, cur_rate) * 1.3], tickformat=".0%")
    return chart_layout(
        fig,
        f"Доля >50K: reference {ref_rate:.1%} → текущий {cur_rate:.1%}",
        340,
        show_legend=False,
    )


def make_feature_distribution(
    reference: pd.DataFrame, current: pd.DataFrame, feature: str
) -> go.Figure:
    if pd.api.types.is_numeric_dtype(reference[feature]):
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=reference[feature].dropna(),
                name="Reference",
                opacity=0.55,
                marker_color="#94a3b8",
                nbinsx=35,
                histnorm="probability density",
            )
        )
        fig.add_trace(
            go.Histogram(
                x=current[feature].dropna(),
                name="Текущий батч",
                opacity=0.6,
                marker_color="#dc2626",
                nbinsx=35,
                histnorm="probability density",
            )
        )
        fig.update_layout(barmode="overlay")
        fig.update_yaxes(title_text="Плотность")
    else:
        categories = (
            pd.concat([reference[feature], current[feature]])
            .astype(str)
            .value_counts()
            .head(10)
            .index
        )
        ref_share = reference[feature].astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        cur_share = current[feature].astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(x=categories, y=ref_share, name="Reference", marker_color="#94a3b8")
        )
        fig.add_trace(
            go.Bar(x=categories, y=cur_share, name="Текущий батч", marker_color="#dc2626")
        )
        fig.update_layout(barmode="group")
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(tickangle=-35)
    return chart_layout(fig, f"Распределение признака «{feature}»", 360)


def make_alert_heatmap(
    df: pd.DataFrame,
    f1_threshold: float,
    drift_threshold: float,
    dp_threshold: float,
) -> go.Figure:
    df = df.tail(15).reset_index(drop=True)
    rules = [
        ("F1 < порога", [bool(row["f1"] < f1_threshold) for _, row in df.iterrows()]),
        ("Дрифт > 30%", [bool(row["drift_share"] > drift_threshold) for _, row in df.iterrows()]),
        ("DP diff > 0.20", [bool(row["dp_diff"] > dp_threshold) for _, row in df.iterrows()]),
    ]
    z = [[1 if value else 0 for value in values] for _, values in rules]
    text = [["ALERT" if value else "OK" for value in values] for _, values in rules]
    x = [f"#{int(row['batch_id'])}\n{phase_label(row['phase'])}" for _, row in df.iterrows()]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=[name for name, _ in rules],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 11, "color": "#111827"},
            colorscale=[[0, "#dcfce7"], [1, "#fca5a5"]],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=5,
            ygap=5,
            hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>",
        )
    )
    return chart_layout(fig, "История срабатываний триггеров", 270, show_legend=False)


def make_fairness_bars(groups: pd.DataFrame) -> go.Figure:
    melted = groups.melt(
        id_vars=["sex"],
        value_vars=["selection_rate", "tpr", "f1"],
        var_name="Метрика",
        value_name="Значение",
    )
    labels = {"selection_rate": "Selection rate", "tpr": "TPR", "f1": "F1"}
    melted["Метрика"] = melted["Метрика"].map(labels)
    fig = px.bar(
        melted,
        x="Метрика",
        y="Значение",
        color="sex",
        barmode="group",
        text=melted["Значение"].map(lambda v: f"{v:.2f}"),
        color_discrete_sequence=["#2563eb", "#f59e0b"],
        labels={"sex": "Пол"},
    )
    fig.update_traces(textposition="outside", textfont_size=10)
    fig.update_yaxes(range=[0, 1.05])
    return chart_layout(fig, "Fairness: сравнение групп", 360)


def make_fairness_timeline(df: pd.DataFrame, dp_threshold: float) -> go.Figure:
    fig = go.Figure()
    add_drift_bands(fig, df)
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["dp_diff"],
            mode="lines+markers",
            name="DP diff",
            line={"color": "#dc2626", "width": 2.5},
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["created_at"],
            y=df["eo_diff"],
            mode="lines+markers",
            name="EO diff",
            line={"color": "#f59e0b", "width": 2},
            marker={"size": 6},
        )
    )
    fig.add_hline(
        y=dp_threshold,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Порог DP {dp_threshold:.2f}",
        annotation_position="top left",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".2f")
    fig.update_xaxes(tickformat="%d.%m")
    return chart_layout(fig, "Разрывы справедливости по батчам", 330)


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
data = load_data()
run = data["run"]
batches = data["batches"]
latest = data.get("latest")

st.title("Мониторинг ML-модели: Adult Income")
st.caption(
    "CatBoost + HalvingRandomSearchCV → симуляция дрифта → Evidently → "
    "fairness по sex → F1 в Prometheus с алертами"
)

if run is None:
    st.warning(
        "В базе пока нет обученной модели. Выполните:\n\n"
        "```powershell\n"
        ".venv\\Scripts\\python.exe -m hwmon.train\n"
        ".venv\\Scripts\\python.exe -m hwmon.simulate --batches 4\n"
        ".venv\\Scripts\\python.exe -m streamlit run app/dashboard.py\n"
        "```"
    )
    st.stop()

meta = run["meta"]
thresholds = meta.get("thresholds", {})
f1_threshold = thresholds.get("f1", F1_ALERT_THRESHOLD)
drift_threshold = thresholds.get("drift_share", DRIFT_SHARE_ALERT_THRESHOLD)
dp_threshold = thresholds.get("dp_diff", DP_DIFF_ALERT_THRESHOLD)
reference_f1 = meta.get("metrics", {}).get("reference", {}).get("f1")
reference_rate = meta.get("positive_rate", {}).get("reference")

st.markdown(
    f'<span class="hwm-run-badge">run {run["run_id"]}</span>'
    f'<span class="hwm-run-badge">{run["dataset"]}</span>'
    f'<span class="hwm-run-badge">{run["model"]}</span>'
    f'<span class="hwm-run-badge">reference F1 {fmt(reference_f1)}</span>',
    unsafe_allow_html=True,
)

if not batches:
    st.info(
        "Модель обучена, но батчей ещё нет. Нажмите **«Сгенерировать батч»** "
        "в сайдбаре или выполните `python -m hwmon.simulate --batches 4`."
    )
    st.stop()

prev = batches[-2] if len(batches) > 1 else None
f1_bad = latest["f1"] < f1_threshold
drift_bad = latest["drift_share"] > drift_threshold
dp_bad = latest["dp_diff"] > dp_threshold
target_bad = bool(latest.get("target_drift"))
active_alerts = []
if f1_bad:
    active_alerts.append(f"F1 {latest['f1']:.3f} < {f1_threshold:.2f}")
if drift_bad:
    active_alerts.append(f"дрифт {latest['drift_share']:.0%} > {drift_threshold:.0%}")
if dp_bad:
    active_alerts.append(f"DP diff {latest['dp_diff']:.3f} > {dp_threshold:.2f}")

render_phase_timeline(pd.DataFrame(batches), latest["batch_id"])

kpi = st.columns(6)
with kpi[0]:
    ref_delta = (
        f" · {latest['f1'] - reference_f1:+.3f}" if reference_f1 is not None else ""
    )
    kpi_card(
        "F1-score",
        fmt(latest["f1"]),
        f"reference {fmt(reference_f1)}{ref_delta}",
        "bad" if f1_bad else "ok",
    )
with kpi[1]:
    kpi_card("ROC AUC", fmt(latest["roc_auc"]), "инвариант к порогу", "neutral")
with kpi[2]:
    kpi_card(
        "Доля дрифта",
        f"{latest['drift_share']:.0%}",
        f"порог {drift_threshold:.0%} · батчей с дрифтом: {int(np.sum([b['drift_share'] > 0 for b in batches]))}",
        "bad" if drift_bad else "ok",
    )
with kpi[3]:
    kpi_card(
        "Target drift",
        "ЕСТЬ" if target_bad else "НЕТ",
        "сдвиг распределения классов",
        "bad" if target_bad else "ok",
    )
with kpi[4]:
    kpi_card(
        "DP diff (sex)",
        fmt(latest["dp_diff"]),
        f"порог {dp_threshold:.2f}",
        "bad" if dp_bad else "warn" if latest["dp_diff"] > dp_threshold * 0.75 else "ok",
    )
with kpi[5]:
    kpi_card(
        "Positive rate",
        f"{latest['positive_rate']:.1%}",
        f"reference {reference_rate:.1%}" if reference_rate is not None else "доля >50K",
        "bad" if target_bad else "ok",
    )

if active_alerts:
    st.markdown(
        '<div class="hwm-alert">🚨 <b>Триггеры сработали:</b> '
        + " · ".join(active_alerts)
        + ". Это ожидаемое поведение мониторинга, а не ошибка модели.</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="hwm-ok">✅ <b>Все триггеры в норме:</b> F1, дрифт и fairness '
        "ниже порогов.</div>",
        unsafe_allow_html=True,
    )

tab_overview, tab_drift, tab_fairness, tab_alerts, tab_model = st.tabs(
    ["📈 Обзор", "🔍 Дрифт", "⚖️ Fairness", "🚨 Триггеры", "🧠 Модель"]
)

df_batches = pd.DataFrame(batches)
df_batches["created_at"] = pd.to_datetime(df_batches["created_at"], utc=True)
batch_df = load_batch_snapshot(int(latest["batch_id"]))
reference_df = load_reference()
psi_df = (
    compute_psi(reference_df, batch_df, data_module.FEATURE_COLS)
    if batch_df is not None
    else None
)

# ---------------------------------------------------------------------------
# Обзор
# ---------------------------------------------------------------------------
with tab_overview:
    left, right = st.columns([2.2, 1])
    with left:
        st.plotly_chart(
            make_quality_figure(df_batches, f1_threshold, reference_f1),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        st.plotly_chart(
            make_gauge(latest["f1"], "F1 сейчас", f1_threshold),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.plotly_chart(
            make_gauge(latest["drift_share"], "Дрифт сейчас", drift_threshold, invert=True),
            width="stretch",
            config={"displayModeBar": False},
        )

    left, right = st.columns([2.2, 1])
    with left:
        st.plotly_chart(
            make_drift_figure(df_batches, drift_threshold),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        st.markdown("#### Что означает текущая фаза")
        explanations = {
            "clean": "Батч из того же распределения, что и reference. Метрики должны быть на уровне reference.",
            "age_shift": "Возраст сдвинут на +5 лет. Evidently ловит ковариатный дрифт, но качество может почти не упасть.",
            "label_shift": "Доля >50K снижена до 5%. Классификатор начинает ошибаться на positives, F1 падает, accuracy при этом растёт — классическая ловушка дисбаланса.",
            "combined": "Одновременно сдвинуты возраст и распределение классов. Самый тяжёлый сценарий для модели.",
        }
        st.info(explanations.get(latest["phase"], ""))
        st.metric(
            "Reference F1",
            fmt(reference_f1),
            delta=None
            if prev is None
            else f"текущий {latest['f1'] - (reference_f1 or 0):+.3f}",
            delta_color="off",
        )
        st.caption(
            "Красные вертикальные полосы на графиках — батчи со сдвигом таргета."
        )

    if psi_df is not None and not psi_df.empty:
        st.markdown('<div class="hwm-section">Top-5 PSI</div>', unsafe_allow_html=True)
        psi_left, psi_right = st.columns([1.35, 1])
        with psi_left:
            st.plotly_chart(
                make_psi_figure(psi_df),
                width="stretch",
                config={"displayModeBar": False},
            )
        with psi_right:
            psi_view = psi_df.head(5).rename(
                columns={"feature": "Признак", "psi": "PSI"}
            )
            st.dataframe(
                psi_view,
                hide_index=True,
                width="stretch",
                column_config={
                    "PSI": st.column_config.NumberColumn(format="%.3f")
                },
            )
            st.caption(
                "PSI — дополнительный показатель стабильности: < 0.10 — норма, "
                "0.10–0.25 — умеренный сдвиг, > 0.25 — сильный. Считается по "
                "децилям reference для чисел и по долям категорий."
            )

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            make_positive_rate_figure(df_batches, reference_rate),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        if batch_df is not None:
            st.plotly_chart(
                make_age_histogram(reference_df, batch_df),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("Снимок батча не найден — пересоздайте батчи.")

    left, right = st.columns([1, 1.2])
    with left:
        if batch_df is not None:
            st.plotly_chart(
                make_target_share(reference_df, batch_df),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("Снимок батча не найден — пересоздайте батчи.")
    with right:
        st.markdown("#### Почему accuracy обманчива")
        st.markdown(
            f"На `label_shift` доля `>50K` падает до 5%, accuracy вырастает "
            f"до {latest['accuracy']:.1%}, но F1 падает до {latest['f1']:.3f}: "
            "модель почти всё относит к «нет дохода». Поэтому мониторим F1, а не accuracy."
        )
        st.caption(
            "PSI показывает силу сдвига, p-value Evidently — статистическую "
            "значимость. На больших батчах p-value ловит даже маленькие "
            "отличия, поэтому смотрим на оба показателя."
        )

    st.markdown("#### Все батчи")
    view = df_batches.copy()
    view["Фаза"] = view["phase"].map(phase_label)
    view["F1"] = view["f1"]
    view["Дрифт"] = view["drift_share"] * 100
    view["Positive"] = view["positive_rate"] * 100
    view["DP diff"] = view["dp_diff"]
    view["Батч"] = view["batch_id"]
    view["Создан"] = pd.to_datetime(view["created_at"]).dt.strftime("%d.%m %H:%M:%S")
    st.dataframe(
        view[["Батч", "Фаза", "Positive", "F1", "Дрифт", "DP diff", "Создан"]],
        hide_index=True,
        width="stretch",
        height=260,
        column_config={
            "Positive": st.column_config.NumberColumn(format="%.1f%%"),
            "F1": st.column_config.NumberColumn(format="%.3f"),
            "Дрифт": st.column_config.NumberColumn(format="%.0f%%"),
            "DP diff": st.column_config.NumberColumn(format="%.3f"),
        },
    )

# ---------------------------------------------------------------------------
# Дрифт
# ---------------------------------------------------------------------------
with tab_drift:
    drift_df = pd.DataFrame(data["drift"])
    if drift_df.empty:
        st.warning("Для этого батча нет таблицы дрифта. Сгенерируйте новый батч.")
    else:
        drift_df["Признак"] = drift_df["feature"]
        drift_df["p-value"] = drift_df["drift_score"]
        drift_df["Сила"] = -np.log10(drift_df["p-value"].clip(lower=1e-12))
        drift_df["Дрифт"] = drift_df["drifted"].map({1: "✅ да", 0: "— нет"})
        drift_df["Метод"] = drift_df["method"].fillna("—")
        drift_df = drift_df.sort_values("p-value")
        target_p = latest.get("target_drift_pvalue")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card(
                "Признаков с дрифтом",
                f"{int(drift_df['drifted'].sum())} / {len(drift_df)}",
                "p < 0.05",
                "bad" if drift_df["drifted"].any() else "ok",
            )
        with m2:
            kpi_card(
                "Target drift",
                "ЕСТЬ" if target_bad else "НЕТ",
                "ValueDrift по income",
                "bad" if target_bad else "ok",
            )
        with m3:
            kpi_card(
                "p-value таргета",
                "—" if target_p is None else f"{float(target_p):.1e}",
                "чем меньше, тем сильнее сдвиг",
                "bad" if target_bad else "ok",
            )
        with m4:
            kpi_card(
                "Метод",
                "KS / χ²",
                "Evidently DataDriftPreset",
                "neutral",
            )

        left, right = st.columns([1.25, 1])
        with left:
            top = drift_df.head(12).iloc[::-1]
            fig = px.bar(
                top,
                x="Сила",
                y="Признак",
                orientation="h",
                color="Дрифт",
                color_discrete_map={"✅ да": "#dc2626", "— нет": "#94a3b8"},
                text=top["p-value"].map(lambda v: f"{v:.1e}"),
            )
            fig.add_vline(
                x=-np.log10(0.05),
                line_dash="dash",
                line_color="#dc2626",
                annotation_text="p = 0.05",
                annotation_position="top",
            )
            fig.update_traces(textposition="outside", textfont_size=9)
            fig.update_xaxes(title_text="−log10(p-value): больше = сильнее дрифт")
            fig = chart_layout(fig, "Сила дрифта по признакам", 500)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with right:
            st.dataframe(
                drift_df[["Признак", "p-value", "Дрифт", "Метод"]],
                hide_index=True,
                width="stretch",
                height=500,
                column_config={
                    "p-value": st.column_config.NumberColumn(format="%.2e")
                },
            )

        st.markdown('<div class="hwm-section">Reference vs текущий батч</div>', unsafe_allow_html=True)
        if batch_df is not None:
            numeric_features = [
                f for f in data_module.FEATURE_COLS if pd.api.types.is_numeric_dtype(reference_df[f])
            ]
            options = list(drift_df["feature"]) + [f for f in numeric_features if f not in set(drift_df["feature"])]
            feature = st.selectbox(
                "Выберите признак, чтобы увидеть, что именно изменилось",
                options=options,
                index=0,
            )
            st.plotly_chart(
                make_feature_distribution(reference_df, batch_df, feature),
                width="stretch",
                config={"displayModeBar": False},
            )
        else:
            st.info("Снимок батча не найден — пересоздайте батчи.")

        st.markdown('<div class="hwm-section">HTML-отчёт Evidently</div>', unsafe_allow_html=True)
        report_path = REPORT_DIR / latest["report_file"] if latest.get("report_file") else None
        if report_path and report_path.exists():
            html = report_path.read_text(encoding="utf-8", errors="ignore")
            st.iframe(html, height=900)
            st.download_button(
                "⬇️ Скачать HTML-отчёт",
                data=html.encode("utf-8"),
                file_name=report_path.name,
                mime="text/html",
            )
        else:
            st.info("HTML-отчёт не найден.")

# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------
with tab_fairness:
    groups = pd.DataFrame(data["fairness"])
    if groups.empty:
        st.warning("Нет fairness-метрик для последнего батча.")
    else:
        selection = groups.set_index("sex")["selection_rate"].astype(float)
        di_ratio = (
            float(selection.min() / selection.max()) if selection.max() > 0 else 1.0
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card(
                "Demographic parity diff",
                fmt(latest["dp_diff"]),
                f"порог {dp_threshold:.2f}",
                "bad" if dp_bad else "warn" if latest["dp_diff"] > dp_threshold * 0.75 else "ok",
            )
        with m2:
            kpi_card(
                "Equalized odds diff",
                fmt(latest["eo_diff"]),
                "разрыв TPR/FPR",
                "warn" if latest["eo_diff"] > 0.1 else "ok",
            )
        with m3:
            kpi_card(
                "Disparate Impact",
                fmt(di_ratio),
                "min/max selection rate; 0.8 — учебный порог",
                "warn" if di_ratio < 0.8 else "ok",
            )
        with m4:
            female = groups[groups["sex"] == "Female"]
            male = groups[groups["sex"] == "Male"]
            kpi_card(
                "Female / Male objects",
                f"{int(female['n'].sum())} / {int(male['n'].sum())}",
                "размер групп в батче",
                "neutral",
            )

        left, right = st.columns([1, 1.35])
        with left:
            display = groups.rename(
                columns={
                    "sex": "Пол",
                    "n": "Объектов",
                    "selection_rate": "Selection rate",
                    "tpr": "TPR",
                    "fpr": "FPR",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                }
            )
            st.dataframe(
                display[["Пол", "Объектов", "Selection rate", "TPR", "F1"]],
                hide_index=True,
                width="stretch",
                column_config={
                    col: st.column_config.NumberColumn(format="%.3f")
                    for col in ["Selection rate", "TPR", "F1"]
                },
            )
            st.caption(
                "**DP diff** — максимальная разница в доле положительных предсказаний. "
                "**EO diff** — максимальный разрыв TPR/FPR. **DI** — отношение "
                "минимальной и максимальной долей решений: < 0.8 в зарубежной "
                "практике считается признаком disparate impact, но это не "
                "универсальный правовой порог. В Adult Income модель заметно реже "
                "предсказывает `>50K` для Female."
            )
        with right:
            st.plotly_chart(
                make_fairness_bars(groups),
                width="stretch",
                config={"displayModeBar": False},
            )

        st.plotly_chart(
            make_fairness_timeline(df_batches, dp_threshold),
            width="stretch",
            config={"displayModeBar": False},
        )

# ---------------------------------------------------------------------------
# Алерты
# ---------------------------------------------------------------------------
with tab_alerts:
    m1, m2, m3 = st.columns(3)
    with m1:
        kpi_card(
            "Триггер F1",
            "FIRING" if f1_bad else "OK",
            f"F1 {latest['f1']:.3f} < {f1_threshold:.2f}",
            "bad" if f1_bad else "ok",
        )
    with m2:
        kpi_card(
            "Триггер дрифта",
            "FIRING" if drift_bad else "OK",
            f"дрифт {latest['drift_share']:.0%} > {drift_threshold:.0%}",
            "bad" if drift_bad else "ok",
        )
    with m3:
        kpi_card(
            "Триггер fairness",
            "FIRING" if dp_bad else "OK",
            f"DP diff {latest['dp_diff']:.3f} > {dp_threshold:.2f}",
            "bad" if dp_bad else "ok",
        )

    st.markdown('<div class="hwm-section">Живой статус Prometheus</div>', unsafe_allow_html=True)
    prom_alerts = fetch_prom_alerts()
    if "_error" in prom_alerts:
        st.warning(
            "Prometheus недоступен. Запустите `docker compose up -d`, "
            "затем создайте батч ещё раз."
        )
    else:
        live = st.columns(3)
        for column, (alert_name, title) in zip(
            live,
            [
                ("ModelF1Low", "ModelF1Low"),
                ("DataDriftHigh", "DataDriftHigh"),
                ("FairnessGapHigh", "FairnessGapHigh"),
            ],
        ):
            item = prom_alerts.get(alert_name)
            state = item["state"] if item else "inactive"
            value = item.get("value") if item else None
            if state == "firing":
                label, status = "FIRING", "bad"
            elif state == "pending":
                label, status = "PENDING", "warn"
            else:
                label, status = "OK", "ok"
            try:
                value_text = f"значение {float(value):.3f}" if value is not None else "нет активного алерта"
            except (TypeError, ValueError):
                value_text = f"значение {value}" if value is not None else "нет активного алерта"
            with column:
                kpi_card(title, label, value_text, status)

    left, right = st.columns([1.6, 1])
    with left:
        st.plotly_chart(
            make_alert_heatmap(df_batches, f1_threshold, drift_threshold, dp_threshold),
            width="stretch",
            config={"displayModeBar": False},
        )
    with right:
        rules_view = pd.DataFrame(
            [
                {
                    "Правило": "ModelF1Low",
                    "Условие": f"F1 < {f1_threshold:.2f}",
                    "Сейчас": f"{latest['f1']:.3f}",
                    "Статус": "🔥 FIRING" if f1_bad else "✅ OK",
                },
                {
                    "Правило": "DataDriftHigh",
                    "Условие": f"дрифт > {drift_threshold:.0%}",
                    "Сейчас": f"{latest['drift_share']:.0%}",
                    "Статус": "🔥 FIRING" if drift_bad else "✅ OK",
                },
                {
                    "Правило": "FairnessGapHigh",
                    "Условие": f"DP diff > {dp_threshold:.2f}",
                    "Сейчас": f"{latest['dp_diff']:.3f}",
                    "Статус": "🔥 FIRING" if dp_bad else "✅ OK",
                },
            ]
        )
        st.dataframe(rules_view, hide_index=True, width="stretch")
        st.caption(
            "Пороги продублированы в `monitoring/prometheus/alerts.yml`. "
            "Prometheus считает их каждые 5 секунд."
        )

    st.markdown('<div class="hwm-section">PromQL и сервисы</div>', unsafe_allow_html=True)
    code_left, code_right = st.columns(2)
    with code_left:
        st.code(
            "hwm_f1 < 0.68\n"
            "hwm_drift_share > 0.30\n"
            "hwm_dp_diff > 0.20",
            language="promql",
        )
        st.code(
            "hwm_alert_f1\nhwm_alert_drift\nhwm_alert_fairness",
            language="text",
        )
    with code_right:
        st.link_button("Открыть Grafana ↗", GRAFANA_URL, width="stretch")
        st.link_button("Открыть Prometheus Alerts ↗", f"{PROMETHEUS_URL}/alerts", width="stretch")
        st.code("docker compose up -d\ndocker compose ps", language="powershell")
        st.caption(
            "Если батч создавался без запущенного Docker, метрики не попадут "
            "в Grafana — создайте батч ещё раз после `docker compose up -d`."
        )

# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
with tab_model:
    search = meta.get("search", {})
    ref_metrics = meta.get("metrics", {}).get("reference", {})
    train_metrics = meta.get("metrics", {}).get("train", {})

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Стратегия", "Halving", "HalvingRandomSearchCV", "neutral")
    with m2:
        kpi_card("CV F1 (best)", fmt(search.get("best_cv_f1")), "HalvingRandomSearchCV", "neutral")
    with m3:
        kpi_card("Reference F1", fmt(ref_metrics.get("f1")), "на отложенной выборке", "ok")
    with m4:
        kpi_card("Reference ROC AUC", fmt(ref_metrics.get("roc_auc")), "ранжирование", "ok")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Лучшие параметры CatBoost")
        best_params = pd.DataFrame(
            [
                {
                    "Параметр": key,
                    "Значение": f"{value:.4f}" if isinstance(value, float) else str(value),
                }
                for key, value in meta.get("best_params", {}).items()
            ]
        )
        st.dataframe(best_params, hide_index=True, width="stretch")

        st.markdown("#### Метрики обучения")
        metrics_df = pd.DataFrame(
            [
                {"Набор": "train", **train_metrics},
                {"Набор": "reference", **ref_metrics},
            ]
        )
        st.dataframe(metrics_df, hide_index=True, width="stretch")
    with right:
        importance = meta.get("feature_importance", {})
        if importance:
            imp_df = (
                pd.DataFrame(
                    [{"Признак": key, "Важность": value} for key, value in importance.items()]
                )
                .sort_values("Важность")
                .tail(12)
            )
            fig = px.bar(
                imp_df,
                x="Важность",
                y="Признак",
                orientation="h",
                color_discrete_sequence=["#2563eb"],
            )
            fig = chart_layout(fig, "Важность признаков (CatBoost)", 430, show_legend=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    candidates = search.get("top_candidates", [])
    if candidates:
        st.markdown("#### Топ кандидатов HalvingRandomSearchCV")
        candidates_df = pd.DataFrame(candidates).rename(
            columns={
                "param_depth": "depth",
                "param_learning_rate": "learning_rate",
                "param_l2_leaf_reg": "l2_leaf_reg",
                "param_iterations": "iterations",
                "param_bagging_temperature": "bagging_temperature",
                "param_random_strength": "random_strength",
                "mean_test_score": "CV F1",
                "std_test_score": "std",
                "rank_test_score": "rank",
            }
        )
        st.dataframe(
            candidates_df,
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.4f")
                for column in ["CV F1", "std", "learning_rate", "l2_leaf_reg"]
                if column in candidates_df
            },
        )
        st.caption(
            "HalvingRandomSearchCV сначала пробует много кандидатов на маленькой "
            "выборке, затем оставляет лучшую треть и увеличивает объём данных."
        )

    with st.expander("Данные и пороги"):
        st.json(
            {
                "dataset": run["dataset"],
                "rows": meta.get("row_counts", {}),
                "features": meta.get("features", {}),
                "thresholds": meta.get("thresholds", {}),
            }
        )

# ---------------------------------------------------------------------------
# Сайдбар
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 HW Monitoring")
    st.caption("Adult Income · CatBoost · Evidently · Prometheus")

    prom_alerts = fetch_prom_alerts()
    if "_error" in prom_alerts:
        st.markdown("🔴 **Prometheus недоступен**")
    else:
        firing = [name for name, item in prom_alerts.items() if item.get("state") == "firing"]
        if firing:
            st.markdown(f"🟠 **Prometheus:** алертов FIRING: {len(firing)}")
        else:
            st.markdown("🟢 **Prometheus:** алертов нет")

    st.divider()
    st.subheader("Симуляция потока")
    phase_options = ["auto"] + list(PHASES)
    phase = st.selectbox(
        "Фаза дрифта",
        options=phase_options,
        format_func=lambda value: "Авто (по кругу)" if value == "auto" else phase_label(value),
    )
    if st.button("▶️ Сгенерировать батч", type="primary", width="stretch"):
        try:
            with st.spinner("Считаю батч, Evidently, fairness и отправляю метрики…"):
                summary = run_batch(phase=None if phase == "auto" else phase)
            st.cache_data.clear()
            st.toast(
                f"Батч {summary['batch_id']}: F1={summary['f1']:.3f}, "
                f"дрифт={summary['drift_share']:.0%}"
            )
            if not summary["pushed_to_prometheus"]:
                st.warning(
                    "Метрики не ушли в Prometheus: проверьте `docker compose up -d`."
                )
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - показываем ошибку в UI
            st.error(f"Не удалось создать батч: {exc}")

    confirm_reset = st.checkbox("Подтвердить сброс истории")
    if st.button("🗑️ Сбросить батчи", disabled=not confirm_reset, width="stretch"):
        reset_simulation()
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("Как показывать")
    st.markdown(
        "1. Откройте вкладку **Обзор** — покажите F1 и дрифт по батчам.\n"
        "2. Перейдите в **Дрифт** — таблица p-value и HTML-отчёт Evidently.\n"
        "3. В **Fairness** покажите разрыв Male/Female.\n"
        "4. В **Триггеры** — статус правил и живой Prometheus.\n"
        "5. Нажмите **Сгенерировать батч** — следующий батч по циклу."
    )

    st.divider()
    st.link_button("Grafana ↗", GRAFANA_URL, width="stretch")
    st.link_button("Prometheus ↗", PROMETHEUS_URL, width="stretch")
    st.link_button("Prometheus Alerts ↗", f"{PROMETHEUS_URL}/alerts", width="stretch")

    with st.expander("Лучшие гиперпараметры"):
        st.json(meta.get("best_params", {}))
    with st.expander("Пороги"):
        st.json(thresholds)
