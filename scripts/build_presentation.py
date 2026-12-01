"""Собирает презентацию по результатам проекта.

Требуется: `py -3 -m pip install python-pptx pillow`
Запуск: py -3 scripts/build_presentation.py
Результат: docs/HW_Monitoring_Presentation.pptx
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, Optional, Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
OUT = ROOT / "docs" / "HW_Monitoring_Presentation.pptx"

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
LIGHT = RGBColor(241, 245, 249)
WHITE = RGBColor(255, 255, 255)
TEAL = RGBColor(15, 118, 110)
BLUE = RGBColor(37, 99, 235)
ORANGE = RGBColor(217, 119, 6)
RED = RGBColor(220, 38, 38)
GREEN = RGBColor(22, 163, 74)
PURPLE = RGBColor(124, 58, 237)

FONT = "Segoe UI"
SW, SH = 13.333, 7.5


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def bg(slide, color=WHITE) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def text(
    slide,
    value: str,
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 18,
    bold: bool = False,
    color: RGBColor = NAVY,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.05,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = value
    p.alignment = align
    p.line_spacing = line_spacing
    for run in p.runs:
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def bullets(
    slide,
    items: Iterable[str],
    x: float,
    y: float,
    w: float,
    h: float,
    size: float = 16,
    color: RGBColor = SLATE,
    gap: float = 7,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for index, item in enumerate(items):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.space_after = Pt(gap)
        p.line_spacing = 1.08
        for run in p.runs:
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.color.rgb = color
    return box


def kicker(slide, value: str, color: RGBColor = TEAL) -> None:
    text(slide, value.upper(), 0.65, 0.38, 11.9, 0.28, 10.5, True, color)


def title(slide, value: str, subtitle: Optional[str] = None) -> None:
    text(slide, value, 0.65, 0.68, 12.0, 0.9, 29, True, NAVY)
    if subtitle:
        text(slide, subtitle, 0.65, 1.46, 12.0, 0.55, 13.5, False, MUTED)


def footer(slide, page: int, dark: bool = False) -> None:
    color = RGBColor(148, 163, 184) if dark else RGBColor(203, 213, 225)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.08), Inches(12.0), Inches(0.01))
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()
    text(slide, "Мониторинг ML · Adult Income", 0.65, 7.14, 8.0, 0.22, 9, False, color)
    text(slide, f"{page:02d}", 12.1, 7.14, 0.55, 0.22, 9, True, color, PP_ALIGN.RIGHT)


def card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    value: str,
    caption: str = "",
    accent: RGBColor = BLUE,
    value_size: float = 24,
) -> None:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = RGBColor(226, 232, 240)
    shape.line.width = Pt(0.8)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.065))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    text(slide, label.upper(), x + 0.16, y + 0.15, w - 0.3, 0.25, 8.5, True, MUTED)
    text(slide, value, x + 0.16, y + 0.38, w - 0.3, 0.45, value_size, True, NAVY)
    if caption:
        text(slide, caption, x + 0.16, y + h - 0.28, w - 0.3, 0.26, 8.5, False, MUTED)


def image_panel(
    slide,
    path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    crop: Optional[Sequence[int]] = None,
    border: bool = True,
) -> None:
    image = Image.open(path).convert("RGB")
    if crop:
        image = image.crop(tuple(crop))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    ratio = image.width / image.height
    if w / h > ratio:
        draw_w, draw_h = h * ratio, h
    else:
        draw_w, draw_h = w, w / ratio
    left = x + (w - draw_w) / 2
    top = y + (h - draw_h) / 2

    if border:
        frame = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(left - 0.05),
            Inches(top - 0.05),
            Inches(draw_w + 0.1),
            Inches(draw_h + 0.1),
        )
        frame.fill.solid()
        frame.fill.fore_color.rgb = WHITE
        frame.line.color.rgb = RGBColor(203, 213, 225)
        frame.line.width = Pt(0.8)

    slide.shapes.add_picture(buffer, Inches(left), Inches(top), Inches(draw_w), Inches(draw_h))


def table(
    slide,
    rows: Sequence[Sequence[str]],
    x: float,
    y: float,
    w: float,
    h: float,
    widths: Optional[Sequence[float]] = None,
    size: float = 11,
    header_fill: RGBColor = NAVY,
    first_col_bold: bool = False,
) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if widths:
        total = sum(widths)
        for index, width in enumerate(widths):
            tbl.columns[index].width = Inches(w * width / total)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (WHITE if r % 2 else LIGHT)
            tf = cell.text_frame
            tf.text = str(value)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in p.runs:
                run.font.name = FONT
                run.font.size = Pt(size)
                run.font.bold = bool(r == 0 or (first_col_bold and c == 0))
                run.font.color.rgb = WHITE if r == 0 else NAVY
    return tbl


def section_number(slide, number: str, value: str, x: float, y: float, w: float, accent: RGBColor) -> None:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.78))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = RGBColor(226, 232, 240)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.07), Inches(0.78))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    text(slide, number, x + 0.2, y + 0.12, 0.35, 0.3, 10, True, accent)
    text(slide, value, x + 0.58, y + 0.16, w - 0.75, 0.5, 12, True, NAVY)


# ---------------------------------------------------------------------------
prs = new_prs()

# 1. Титул
slide = blank(prs)
bg(slide, NAVY)
accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.12), Inches(SH))
accent.fill.solid()
accent.fill.fore_color.rgb = TEAL
accent.line.fill.background()
text(slide, "УЧЕБНЫЙ ПРОЕКТ · МОНИТОРИНГ МАШИННОГО ОБУЧЕНИЯ", 0.8, 0.75, 11.8, 0.35, 12, True, RGBColor(94, 234, 212))
text(slide, "Система мониторинга\nML-модели", 0.8, 1.55, 11.4, 1.7, 44, True, WHITE, line_spacing=0.95)
text(
    slide,
    "Adult Income · CatBoost · Evidently · Fairness · Prometheus / Grafana",
    0.8,
    3.55,
    11.8,
    0.5,
    17,
    False,
    RGBColor(203, 213, 225),
)
card(slide, 0.8, 4.75, 3.7, 1.2, "Модель", "F1 0.715", "reference, CatBoost", TEAL, 25)
card(slide, 4.75, 4.75, 3.7, 1.2, "Дрифт", "92%", "11 из 12 признаков", RED, 25)
card(slide, 8.7, 4.75, 3.8, 1.2, "Алерты", "2 FIRING", "ModelF1Low · DataDriftHigh", ORANGE, 25)
text(slide, "6 пунктов ТЗ · Streamlit + Grafana · воспроизводимый пайплайн", 0.8, 6.55, 11.8, 0.3, 12, False, RGBColor(148, 163, 184))

# 2. Задание → решение
slide = blank(prs)
kicker(slide, "Задание и результат")
title(slide, "Что требовалось — и что реализовано", "Все шесть пунктов практического задания закрыты и подтверждены артефактами")
task_rows = [
    ("01", "Датасет", "Adult Income, ~48.8k строк, sex + age + income", "вместо credit-g"),
    ("02", "Модель", "CatBoost + HalvingRandomSearchCV", "12 кандидатов, F1"),
    ("03", "Дрифт", "age +5 и сдвиг доли классов до 5%", "4 фазы батчей"),
    ("04", "Evidently", "DataDriftPreset + ValueDrift, HTML-отчёт", "11/12 признаков"),
    ("05", "Fairness", "DP diff, EO diff, DI по sex", "Fairlearn"),
    ("06", "Prometheus", "F1, дрифт, fairness → алерты", "2 FIRING"),
]
yy = 1.85
for number, name, what, note in task_rows:
    section_number(slide, number, name, 0.65, yy, 3.45, TEAL)
    text(slide, what, 4.35, yy + 0.1, 4.8, 0.5, 11.5, False, SLATE)
    text(slide, note, 9.25, yy + 0.1, 3.5, 0.5, 10.5, True, TEAL)
    yy += 0.82
text(slide, "Streamlit-дашборд · Grafana · PSI · DI · Model Card · Runbook · тесты", 0.65, 6.86, 11.9, 0.2, 9.5, False, MUTED)
footer(slide, 2)

# 3. Архитектура
slide = blank(prs)
kicker(slide, "Архитектура")
title(slide, "Как устроена система мониторинга", "Поток данных, расчёт проверок, хранение и уведомления разделены")
boxes = [
    ("Данные", "train / reference / stream", BLUE),
    ("Модель", "CatBoost + Halving", TEAL),
    ("Батч", "снимок потока + дрифт", ORANGE),
    ("Проверки", "Evidently + Fairlearn", PURPLE),
    ("Хранилище", "SQLite + снимки", SLATE),
    ("Наблюдаемость", "Prometheus + Grafana", RED),
]
x = 0.55
for name, caption, color in boxes:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.25), Inches(1.95), Inches(1.3))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = color
    shape.line.width = Pt(1.6)
    text(slide, name, x + 0.12, 2.42, 1.7, 0.35, 14, True, color, PP_ALIGN.CENTER)
    text(slide, caption, x + 0.12, 2.83, 1.7, 0.55, 9.2, False, MUTED, PP_ALIGN.CENTER)
    if x < 10.5:
        arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 1.98), Inches(2.73), Inches(0.35), Inches(0.28))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = RGBColor(203, 213, 225)
        arrow.line.fill.background()
    x += 2.1
bullets(
    slide,
    [
        "Прогноз и фактический исход приходят с разной задержкой — в учебном проекте исход известен сразу.",
        "Каждый батч сохраняется в SQLite и CSV, поэтому проверку можно воспроизвести по версии данных.",
        "Evidently отвечает за сдвиг распределений, Fairlearn — за групповые различия.",
        "Prometheus хранит метрики, Grafana показывает тренды и триггеры, Streamlit — человеческую историю.",
    ],
    0.8,
    4.25,
    11.7,
    1.8,
    14.5,
)
text(slide, "Ключевой принцип: сигнал → проверка → решение, а не «переобучить на всякий случай»", 0.8, 6.3, 11.7, 0.35, 12, True, TEAL)
footer(slide, 3)

# 4. Данные и модель
slide = blank(prs)
kicker(slide, "Данные и модель")
title(slide, "Adult Income + CatBoost + HalvingRandomSearchCV", "Датасет взят другой — задание допускает «например»; fairness по sex сохранён")
bullets(
    slide,
    [
        "48 842 строки; train 29 305 / reference 9 768 / stream 9 769.",
        "12 признаков: 5 числовых и 7 категориальных, включая sex.",
        "Halving: 12 кандидатов, 3 фолда, scoring = F1; 4 000 → 12 000 строк.",
        "Лучший кандидат: depth 5, 400 итераций, learning_rate 0.0583.",
    ],
    0.7,
    1.95,
    6.1,
    2.2,
    13.5,
)
card(slide, 7.15, 1.9, 2.75, 1.12, "CV F1", "0.689", "лучший кандидат", TEAL)
card(slide, 10.05, 1.9, 2.75, 1.12, "Reference F1", "0.715", "отложенная выборка", BLUE)
card(slide, 7.15, 3.2, 2.75, 1.12, "ROC AUC", "0.929", "ранжирование", PURPLE)
card(slide, 10.05, 3.2, 2.75, 1.12, "Accuracy", "0.876", "не основная метрика", MUTED)
text(slide, "Почему не accuracy?", 7.15, 4.7, 5.6, 0.3, 13, True, ORANGE)
bullets(
    slide,
    [
        "Положительный класс — только 24%; при 5% positives accuracy растёт, а F1 падает.",
        "F1 и ROC AUC показывают качество на редком классе и не маскируют дисбаланс.",
    ],
    7.15,
    5.05,
    5.55,
    1.1,
    11.5,
)
text(slide, "Модель обучена на исторических данных 1994 года — это ограничение кейса, а не production-системы.", 0.7, 6.45, 12.0, 0.3, 10.5, False, MUTED)
footer(slide, 4)

# 5. Дрифт
slide = blank(prs)
kicker(slide, "Симуляция дрифта")
title(slide, "Четыре сценария: от нормы до комбинированного дрифта", "Батч 2 500 строк; каждый сценарий повторяем и сохраняется на диск")
phases = [
    ("clean", "без изменений", "0%", GREEN),
    ("age +5", "возраст +5 лет", "25%", ORANGE),
    ("label shift", "доля >50K → 5%", "92%", RED),
    ("combined", "возраст + классы", "92%", PURPLE),
]
x = 0.7
for name, caption, drift, color in phases:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.95), Inches(2.85), Inches(1.15))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = color
    shape.line.width = Pt(1.5)
    text(slide, name, x + 0.15, 2.1, 2.5, 0.3, 14, True, color)
    text(slide, caption, x + 0.15, 2.45, 2.5, 0.3, 10.5, False, SLATE)
    text(slide, drift + " дрифт", x + 0.15, 2.75, 2.5, 0.25, 10, True, color)
    x += 3.05
table(
    slide,
    [
        ["Батч", "Фаза", "F1", "Дрифт", "Positive", "Target drift"],
        ["0", "clean", "0.717", "0%", "24.1%", "нет"],
        ["1", "age_shift", "0.709", "25%", "23.4%", "нет"],
        ["2", "label_shift", "0.505", "92%", "5.0%", "да"],
        ["3", "combined", "0.521", "92%", "5.0%", "да"],
    ],
    0.7,
    3.55,
    11.95,
    2.3,
    [1.0, 2.4, 1.4, 1.4, 1.5, 1.8],
    12,
)
text(slide, "age_shift почти не роняет F1 — ковариатный сдвиг не всегда равен деградации качества.", 0.7, 6.15, 11.9, 0.3, 12, False, MUTED)
footer(slide, 5)

# 6. Evidently
slide = blank(prs)
kicker(slide, "Evidently")
title(slide, "Evidently нашёл дрифт: 11 из 12 признаков", "DataDriftPreset: KS для чисел, χ² для категорий; отдельно проверяется таргет")
bullets(
    slide,
    [
        "11/12 признаков дрифтуют при p < 0.05.",
        "Target drift по income: p = 5.4e-109.",
        "HTML-отчёт хранится в artifacts/reports и встроен в Streamlit.",
        "Сильнее всего: relationship, marital-status, age, occupation.",
        "p-value — значимость; PSI — размер эффекта. Это разные вопросы.",
    ],
    0.65,
    1.95,
    4.35,
    3.2,
    12.5,
)
image_panel(slide, SHOTS / "02_streamlit_drift.png", 5.1, 1.82, 7.6, 4.55, crop=(300, 70, 1600, 1150))
text(slide, "Вывод: статистически значимый сдвиг есть, но интерпретация требует размера эффекта и бизнес-контекста.", 0.65, 6.35, 12.0, 0.3, 11, False, MUTED)
footer(slide, 6)

# 7. Fairness
slide = blank(prs)
kicker(slide, "Fairness по sex")
title(slide, "Групповые различия видны и измерены", "Fairlearn: DP diff, EO diff, DI и метрики по группам")
card(slide, 0.65, 1.85, 2.25, 1.1, "DP diff", "0.090", "порог 0.20", GREEN)
card(slide, 3.05, 1.85, 2.25, 1.1, "EO diff", "0.100", "TPR / FPR", ORANGE)
card(slide, 5.45, 1.85, 2.25, 1.1, "DI", "0.210", "min/max, 0.8", RED)
bullets(
    slide,
    [
        "Female: selection rate 2.4%, TPR 60%, F1 0.500.",
        "Male: selection rate 11.4%, TPR 70%, F1 0.524.",
        "DP diff и EO diff ниже порогов, но DI < 0.8 — признак disparate impact.",
        "Это известно для Adult Income; авто-исправления bias нет, есть измерение и сигнал.",
    ],
    0.65,
    3.2,
    5.0,
    2.3,
    12,
)
image_panel(slide, SHOTS / "04_streamlit_fairness.png", 5.8, 3.1, 6.95, 3.4, crop=(300, 420, 1600, 1100))
text(slide, "0.8 — учебный ориентир, не универсальный правовой порог.", 0.65, 6.5, 12.0, 0.3, 10, False, MUTED)
footer(slide, 7)

# 8. Streamlit dashboard
slide = blank(prs)
kicker(slide, "Streamlit")
title(slide, "Дашборд: история, качество, дрифт и триггеры", "Один экран для разбора инцидента и демонстрации")
image_panel(slide, SHOTS / "01_streamlit_overview.png", 0.55, 1.78, 8.35, 5.05, crop=(300, 80, 1600, 1200))
bullets(
    slide,
    [
        "Фазы и текущий батч.",
        "KPI и баннер триггеров.",
        "F1/ROC + reference и порог.",
        "Gauge F1 и дрифта.",
        "Дрифт по батчам.",
        "Вкладки: обзор, дрифт, fairness, триггеры, модель.",
    ],
    9.15,
    1.95,
    3.55,
    3.9,
    10.8,
)
text(slide, "Скриншот: docs/screenshots/01_streamlit_overview.png", 0.55, 6.85, 8.2, 0.2, 8.5, False, MUTED)
footer(slide, 8)

# 9. PSI
slide = blank(prs)
kicker(slide, "Effect size")
title(slide, "Top-5 PSI: почему p-value недостаточно", "На одном и том же батче Evidently видит 92% дрифта, а PSI — сильный сдвиг только у age")
image_panel(slide, SHOTS / "10_streamlit_overview_lower.png", 0.55, 1.78, 7.7, 4.6, crop=(300, 120, 1600, 1150))
bullets(
    slide,
    [
        "age: PSI 0.269 (> 0.25) — сильный сдвиг.",
        "native-country: 0.059, relationship: 0.052 — ниже 0.10.",
        "p-value зависит от объёма: на 2 500 строк ловит даже малые отличия.",
        "PSI показывает величину сдвига; смотрим оба показателя.",
    ],
    8.45,
    1.95,
    4.2,
    3.4,
    12,
)
text(slide, "Практический вывод: не приравнивать статистическую значимость к необходимости переобучения.", 0.55, 6.9, 12.0, 0.2, 10, False, MUTED)
footer(slide, 9)

# 10. Prometheus + Grafana
slide = blank(prs)
kicker(slide, "Prometheus + Grafana")
title(slide, "Метрики, тренды и триггеры — в одном месте", "Pushgateway → Prometheus (scrape 5s) → Grafana; правила пересчитываются каждые 5s")
image_panel(slide, SHOTS / "07_grafana_top.png", 0.55, 1.8, 8.55, 4.7, crop=(0, 0, 1600, 980))
bullets(
    slide,
    [
        "16+ метрик: F1, ROC AUC, drift share, target drift, DP/EO, F1 by sex.",
        "Три правила: F1 < 0.68, дрифт > 30%, DP diff > 0.20.",
        "Панели триггеров FIRING/OK и текущая фаза.",
        "Grafana и Streamlit читают один и тот же Prometheus/SQLite.",
    ],
    9.3,
    1.95,
    3.4,
    3.5,
    10.8,
)
text(slide, "Скриншоты: docs/screenshots/07_grafana_top.png · 08_grafana_lower.png", 0.55, 6.65, 9.0, 0.2, 8.5, False, MUTED)
footer(slide, 10)

# 11. Триггеры
slide = blank(prs)
kicker(slide, "Триггеры")
title(slide, "Что именно сработало", "4 срабатывания правил в финальном прогоне; 2 активных алерта в Prometheus")
image_panel(slide, SHOTS / "05_streamlit_triggers.png", 0.55, 1.8, 7.2, 4.9, crop=(300, 430, 1600, 1150))
table(
    slide,
    [
        ["Батч", "F1", "Дрифт", "Сработало"],
        ["0 clean", "0.717", "0%", "—"],
        ["1 age", "0.709", "25%", "—"],
        ["2 label", "0.505", "92%", "F1 + drift"],
        ["3 combined", "0.521", "92%", "F1 + drift"],
    ],
    7.95,
    1.95,
    4.7,
    2.2,
    [1.4, 1.0, 1.0, 1.7],
    10.5,
)
text(slide, "2 алерта", 7.95, 4.45, 4.7, 0.35, 18, True, RED)
text(slide, "ModelF1Low · DataDriftHigh", 7.95, 4.82, 4.7, 0.3, 11, True, SLATE)
text(slide, "FairnessGapHigh — OK", 7.95, 5.15, 4.7, 0.3, 11, True, GREEN)
text(slide, "Автоматического переобучения нет: алерты только сигнализируют.", 7.95, 5.65, 4.7, 0.65, 10.5, False, MUTED)
footer(slide, 11)

# 12. Результаты
slide = blank(prs)
kicker(slide, "Результаты")
title(slide, "Что показывают цифры", "Чистый батч — норма; сдвиг классов — деградация; accuracy при этом вводит в заблуждение")
table(
    slide,
    [
        ["Батч", "Фаза", "F1", "Precision", "Recall", "Accuracy", "Дрифт"],
        ["0", "clean", "0.717", "0.800", "0.650", "0.876", "0%"],
        ["1", "age_shift", "0.709", "0.764", "0.662", "0.873", "25%"],
        ["2", "label_shift", "0.505", "0.413", "0.648", "0.937", "92%"],
        ["3", "combined", "0.521", "0.420", "0.688", "0.937", "92%"],
    ],
    0.7,
    1.9,
    12.0,
    2.45,
    [1.0, 2.2, 1.2, 1.5, 1.2, 1.4, 1.2],
    12,
)
bullets(
    slide,
    [
        "F1 падает с 0.717 до 0.505–0.521 — это ожидаемая реакция на сдвиг классов.",
        "Accuracy растёт до 0.937, потому что positive rate падает до 5%: модель почти всё относит к «нет дохода».",
        "ROC AUC почти не меняется (0.93) — ранжирование устойчиво, страдает порог/калибровка.",
        "Именно поэтому алерт настроен на F1, а не на accuracy.",
    ],
    0.7,
    4.7,
    11.9,
    1.75,
    12.5,
)
footer(slide, 12)

# 13. Соответствие
slide = blank(prs)
kicker(slide, "Соответствие")
title(slide, "Требования ТЗ и рекомендации из презентации", "Все шесть пунктов закрыты; дополнительные практики тоже внедрены")
table(
    slide,
    [
        ["Требование", "Статус", "Артефакт"],
        ["Датасет", "✓", "Adult Income, data.py"],
        ["CatBoost + Halving", "✓", "train.py, Model tab"],
        ["Дрифт age +5 / классы", "✓", "simulate.py, 4 фазы"],
        ["Evidently → дрифт", "✓", "02_streamlit_drift.png"],
        ["Fairness по sex", "✓", "04_streamlit_fairness.png"],
        ["F1 → Prometheus → алерт", "✓", "09_prometheus_alerts.png"],
        ["Top-5 PSI", "✓", "10_streamlit_overview_lower.png"],
        ["DI для protected attribute", "✓", "Fairness tab"],
        ["Model Card + Runbook", "✓", "docs/MODEL_CARD.md, docs/RUNBOOK.md"],
    ],
    0.7,
    1.85,
    7.6,
    4.3,
    [3.2, 0.9, 3.5],
    10.8,
    first_col_bold=True,
)
card(slide, 8.75, 1.9, 3.85, 1.1, "Итог", "6 / 6", "пунктов ТЗ", GREEN, 27)
card(slide, 8.75, 3.2, 3.85, 1.1, "Проверки", "7 passed", "unit-тесты", BLUE, 24)
card(slide, 8.75, 4.5, 3.85, 1.1, "Демо", "4 батча", "clean → combined", TEAL, 24)
text(slide, "Скриншоты и README доступны в репозитории; сервисы воспроизводятся одной командой.", 0.7, 6.45, 11.9, 0.3, 10.5, False, MUTED)
footer(slide, 13)

# 14. Ограничения и развитие
slide = blank(prs)
kicker(slide, "Ограничения и развитие")
title(slide, "Что честно указать в выводах", "Учебный проект показывает механику, но не заменяет production-процесс")
left = [
    "Дрифт синтетический: age +5 и изменение доли классов.",
    "Нет автоматического переобучения — только сигнал и регламент.",
    "Батч 2 500 строк; fairness на малых группах шумит.",
    "Adult Income исторически смещён по sex и расе.",
]
right = [
    "MLflow для версий модели и экспериментов.",
    "Airflow для ежедневных проверок и отчётов.",
    "Порог и policy утвердить с владельцем модели.",
    "Реальный поток данных и задержка фактических исходов.",
]
text(slide, "Сейчас", 0.7, 1.9, 5.8, 0.3, 15, True, ORANGE)
bullets(slide, left, 0.7, 2.3, 5.7, 2.5, 12.5)
text(slide, "Следующие шаги", 6.8, 1.9, 5.8, 0.3, 15, True, TEAL)
bullets(slide, right, 6.8, 2.3, 5.8, 2.5, 12.5)
text(slide, "Маршрут реакции", 0.7, 4.25, 3.5, 0.3, 13, True, NAVY)
route = [
    ("01", "Сигнал", "подтвердить"),
    ("02", "Причина", "данные / модель"),
    ("03", "Риск", "кому вред"),
    ("04", "Мера", "исправить / ограничить"),
    ("05", "Запись", "проверить эффект"),
]
x = 0.65
for number, name, caption in route:
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.65), Inches(2.2), Inches(0.9))
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = RGBColor(226, 232, 240)
    shape.line.width = Pt(0.8)
    text(slide, number, x + 0.12, 4.72, 0.35, 0.2, 8.5, True, TEAL)
    text(slide, name, x + 0.12, 4.95, 1.95, 0.25, 11, True, NAVY)
    text(slide, caption, x + 0.12, 5.2, 1.95, 0.2, 8.2, False, MUTED)
    x += 2.42

text(slide, "Главный результат: система не «красит графики», а доводит сигнал до проверяемого решения.", 0.7, 5.85, 11.9, 0.4, 13.5, True, TEAL)
text(slide, "Следующий уровень зрелости — Model Card, Runbook и утверждённый регламент переобучения; они уже добавлены в docs/.", 0.7, 6.35, 11.9, 0.35, 10.5, False, MUTED)
footer(slide, 14)

# 15. Финал
slide = blank(prs)
bg(slide, NAVY)
accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.12), Inches(SH))
accent.fill.solid()
accent.fill.fore_color.rgb = TEAL
accent.line.fill.background()
text(slide, "СПАСИБО ЗА ВНИМАНИЕ", 0.8, 0.9, 11.8, 0.35, 12, True, RGBColor(94, 234, 212))
text(slide, "Вопросы?", 0.8, 1.5, 11.5, 1.0, 44, True, WHITE)
text(
    slide,
    "GitHub: github.com/NexPG/hw-monitoring-system\n"
    "Streamlit: localhost:8501  ·  Grafana: localhost:3000  ·  Prometheus: localhost:9090",
    0.8,
    2.8,
    11.8,
    1.1,
    14,
    False,
    RGBColor(203, 213, 225),
)
text(slide, "Быстрый запуск", 0.8, 4.35, 5.0, 0.3, 11, True, RGBColor(148, 163, 184))
text(
    slide,
    ".venv\\Scripts\\python.exe -m hwmon.train\n"
    "docker compose up -d\n"
    ".venv\\Scripts\\python.exe -m hwmon.simulate --batches 4\n"
    ".venv\\Scripts\\python.exe -m streamlit run app/dashboard.py",
    0.8,
    4.7,
    7.2,
    1.7,
    11.5,
    False,
    RGBColor(226, 232, 240),
)
text(slide, "Материалы", 8.6, 4.35, 3.9, 0.3, 11, True, RGBColor(148, 163, 184))
bullets(
    slide,
    ["README со скриншотами", "Model Card", "Runbook", "Тесты"],
    8.6,
    4.7,
    3.9,
    1.6,
    11.5,
    RGBColor(226, 232, 240),
)
footer(slide, 15, dark=True)

prs.save(OUT)
print(f"saved: {OUT}")
print(f"slides: {len(prs.slides)}")
