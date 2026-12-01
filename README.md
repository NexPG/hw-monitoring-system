# Система мониторинга ML-модели (учебный проект)

Мониторинг бинарного классификатора на датасете **Adult Income**: качество,
дрифт данных, fairness по полу и алерты. Модель — **CatBoost**, гиперпараметры
подбираются через **HalvingRandomSearchCV**, дрифт ищется **Evidently**,
метрики уходят в **Prometheus**, графики — в **Streamlit** и **Grafana**.

## Соответствие заданию

| № | Что просили | Что сделано |
|---|-------------|-------------|
| 01 | Взять датасет (например, credit-g) | **Adult Income** (OpenML `adult` v2, ~48.8k строк): таргет `income`, защищённый признак `sex`, числовой `age` |
| 02 | Обучить модель (например, CatBoost) | `CatBoostClassifier` + подбор гиперпараметров `HalvingRandomSearchCV` (12 кандидатов, 3 фолда, F1) |
| 03 | Сымитировать дрифт: `age` +5, изменить распределение классов | Фазы `age_shift` (+5 лет), `label_shift` (доля `>50K` → 5%), `combined` (оба сразу) |
| 04 | Запустить Evidently → найти дрифт | `DataDriftPreset` по 12 признакам + `ValueDrift` по таргету: HTML-отчёт, таблица дрифта, p-value |
| 05 | Посчитать fairness по `sex` | Fairlearn: метрики по группам, **demographic parity difference**, **equalized odds difference** |
| 06 | Экспортировать F1 в Prometheus → настроить алерт | Pushgateway → Prometheus, правила `ModelF1Low` / `DataDriftHigh` / `FairnessGapHigh`, дашборд Grafana |

## Архитектура

```
Adult Income (OpenML / UCI)
        │
        ▼
  prepare_data: train 60% / reference 20% / stream 20%
        │
        ▼
  train.py: CatBoost + HalvingRandomSearchCV ──► artifacts/model.cbm
        │
        ▼
  simulate.py: снимок потока → apply_drift → predict
        │
        ├──► метрики качества (F1, ROC AUC, …)
        ├──► Evidently Report ──► HTML-отчёт + таблица дрифта
        ├──► Fairlearn ──► DP diff / EO diff / метрики по sex
        ├──► SQLite (data/monitoring.db) ──► Streamlit-дашборд
        └──► Pushgateway ──► Prometheus ──► алерты ──► Grafana
```

## Структура проекта

```
app/dashboard.py                  Streamlit-дашборд
data/                             датасет, SQLite и снимки батчей (генерируется)
artifacts/                        модель, метаданные и HTML-отчёты (генерируется)
src/hwmon/
  config.py                       пути, пороги, константы
  data.py                         загрузка Adult Income, очистка, split
  model.py                        sklearn-совместимая обёртка CatBoost
  train.py                        CatBoost + HalvingRandomSearchCV
  drift.py                        симуляция дрифта + Evidently
  psi.py                          Top-5 PSI (стабильность распределений)
  fairness.py                     Fairlearn-метрики по sex
  simulate.py                     обработка одного батча
  demo_history.py                 длинная демо-история (30 дней)
  store.py                        SQLite-хранилище
  prom_export.py                  экспорт метрик в Pushgateway
monitoring/
  prometheus/                     конфиг и правила алертов
  grafana/                        provisioning + JSON-дашборд
  prometheus-data/                TSDB-блоки для backfill (генерируется)
docker-compose.yml                Prometheus + Pushgateway + Grafana
scripts/backfill_prometheus.py    загрузка истории в Prometheus
docs/MODEL_CARD.md                паспорт модели
docs/RUNBOOK.md                   регламент реакции на алерты
docs/HW_Monitoring_Presentation.pptx  презентация проекта
tests/                            unit-тесты на дрифт, PSI, fairness, хранилище
```

## Быстрый старт (Windows / PowerShell)

Требования: Python 3.10+ (проверено на 3.12), Docker Desktop.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .

# 1. Обучить модель (полный подбор ~10-15 минут, --quick ~3-4 минуты)
.\.venv\Scripts\python.exe -m hwmon.train

# 2. Поднять Prometheus + Pushgateway + Grafana
docker compose up -d

# 3. Сгенерировать 4 батча: clean → age_shift → label_shift → combined
.\.venv\Scripts\python.exe -m hwmon.simulate --batches 4

# 4. Открыть дашборд
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Либо одной командой:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
```

Адреса:

| Сервис | URL |
|--------|-----|
| Streamlit-дашборд | http://localhost:8501 |
| Grafana | http://localhost:3000 (анонимный доступ, без логина) |
| Prometheus | http://localhost:9090 |
| Pushgateway | http://localhost:9091 |

## Что показывает интерфейс

### Streamlit (http://localhost:8501)

- **Обзор** — таймлайн фаз, KPI с цветовыми статусами, F1/ROC AUC по батчам,
  gauge-индикаторы F1 и дрифта, Top-5 PSI, доля positive, распределение
  `age` в reference и текущем батче, таблица всех батчей.
- **Дрифт** — сколько признаков поехало, p-value таргета, сила дрифта
  по признакам, выбор любого признака и сравнение его распределения
  reference/current, встроенный HTML-отчёт Evidently.
- **Fairness** — DP diff, EO diff, DI, метрики по Female/Male, сравнение
  групп и динамика разрывов по батчам.
- **Триггеры** — статусы трёх правил, живое состояние алертов в Prometheus,
  heatmap срабатываний по каждому батчу, PromQL и ссылки на сервисы.
- **Модель** — метрики обучения, лучшие гиперпараметры, топ кандидатов
  HalvingRandomSearchCV и важность признаков.

### Grafana (http://localhost:3000 → HW Monitoring)

- Верхний ряд: три панели триггеров (`FIRING` / `OK`), текущая фаза,
  сравнение текущего F1 с reference.
- Дальше: gauge F1 и дрифта, графики F1/ROC AUC, дрифта, fairness,
  F1 по полу, positive rate, target drift, p-value, падение F1
  относительно reference и номер батча.
- Алерты считает Prometheus: http://localhost:9090/alerts.

## Скриншоты

Скриншоты сняты на 30-дневной демонстрационной истории: 30 батчей,
несколько эпизодов дрифта, последний батч — `combined`. F1 = 0.503,
дрифт = 92%, в Prometheus два активных алерта. Отдельно показаны
чистый батч и сдвиг `age` из короткого контрольного прогона.

### Streamlit: обзор

[![Streamlit — обзор](docs/screenshots/01_streamlit_overview.png)](docs/screenshots/01_streamlit_overview.png)

Что показано:

- 30-дневная история, последние 8 батчей в таймлайне;
- KPI: F1 0.503 при reference 0.715, ROC AUC 0.923, дрифт 92%,
  target drift, DP diff, positive rate 5%;
- красная плашка сработавших триггеров;
- график F1/ROC за 30 дней: несколько эпизодов падения и восстановления;
- gauge F1 и дрифта с порогами;
- линия доли дрифта по батчам с красной зоной событий;
- «Что означает текущая фаза» — расшифровка текущего сценария.

Здесь видно главный сюжет: модель долго работает штатно, затем несколько
раз ловит сдвиг классов, F1 падает до ~0.50, а после восстановления
возвращается к ~0.72.

### Streamlit: обзор, нижняя часть — PSI и распределения

[![Streamlit — PSI и распределения](docs/screenshots/10_streamlit_overview_lower.png)](docs/screenshots/10_streamlit_overview_lower.png)

Что показано:

- **Top-5 PSI**: `age` = 0.240 (сильный сдвиг), остальные признаки < 0.10;
- положительный класс: reference 23.9% → текущий 5.0%;
- гистограмма возраста: reference 38.5 → текущий 41.7 (+3.1 года);
- пояснение, почему accuracy обманчива при дисбалансе;
- полная таблица 30 батчей.

PSI здесь важен как **размер эффекта**: p-value Evidently показывает
статистическую значимость, а PSI — величину сдвига. На больших батчах
p-value ловит даже маленькие отличия.

### Streamlit: чистый батч и age_shift

Эти два скриншота сделаны на отдельном коротком прогоне — чтобы показать
контраст «норма» и «сдвиг возраста» крупным планом.

[![Streamlit — чистый батч](docs/screenshots/11_clean_overview.png)](docs/screenshots/11_clean_overview.png)

Что показано:

- F1 = 0.717, ROC AUC = 0.932, дрифт = 0%, target drift — нет;
- positive rate 24.1% — как в reference;
- зелёный баннер «Все триггеры в норме»;
- ни одного активного алерта в Prometheus.

Это базовая точка: модель работает штатно, мониторинг молчит.

### Streamlit: сдвиг age +5

[![Streamlit — age shift](docs/screenshots/12_age_shift_overview.png)](docs/screenshots/12_age_shift_overview.png)

[![Streamlit — age shift, PSI и распределение](docs/screenshots/13_age_shift_lower.png)](docs/screenshots/13_age_shift_lower.png)

Что показано:

- возраст сдвинут на +5 лет: среднее 38.5 → 43.5;
- дрифт 25% признаков, target drift — нет;
- PSI для `age` = 0.293 (> 0.25) — сильный сдвиг;
- F1 почти не изменился (0.709), алерты не сработали.

Это важный вывод: **дрифт признака не всегда означает деградацию
качества**. Мониторинг фиксирует изменение, а решение о реакции
принимается отдельно.

### Streamlit: дрифт и Evidently

[![Streamlit — дрифт](docs/screenshots/02_streamlit_drift.png)](docs/screenshots/02_streamlit_drift.png)

Что показано:

- **11 / 12** признаков с дрифтом (p < 0.05);
- target drift по `income` и p-value `5.4e-109`;
- сила дрифта `−log10(p)` по признакам: сильнее всего поехали
  `relationship`, `marital-status`, `age`, `occupation`;
- таблица p-value и методов (KS для числовых, χ² для категориальных);
- выбор любого признака и сравнение его распределения
  reference vs current — видно, что именно изменилось в батче.

[![Evidently HTML-отчёт](docs/screenshots/03_evidently_report.png)](docs/screenshots/03_evidently_report.png)

Встроенный HTML-отчёт Evidently: `Dataset Drift` обнаружен,
11 drifted columns из 12, разбивка по колонкам с распределениями
reference/current и статистическими тестами. Отчёт можно скачать
кнопкой под таблицей.

### Streamlit: fairness

[![Streamlit — fairness](docs/screenshots/04_streamlit_fairness.png)](docs/screenshots/04_streamlit_fairness.png)

Что показано:

- DP diff = 0.086, EO diff = 0.169, DI = 0.184;
- размеры групп Female / Male = 972 / 1528;
- метрики по группам: selection rate (0.020 против 0.106), TPR 47.8% / 64.7%;
- наглядное сравнение Female/Male по selection rate, TPR и F1;
- динамика DP/EO по 30 батчам с линией порога 0.20.

DI < 0.8 — учебный ориентир disparate impact, а не универсальный
правовой порог. Видно, что модель заметно реже предсказывает `>50K`
для Female — это известный дисбаланс Adult Income.

### Streamlit: триггеры

[![Streamlit — триггеры](docs/screenshots/05_streamlit_triggers.png)](docs/screenshots/05_streamlit_triggers.png)

Что показано:

- три правила: F1 < 0.68 (`FIRING`), дрифт > 30% (`FIRING`),
  DP diff > 0.20 (`OK`);
- **живые статусы Prometheus** — те же алерты, которые видит Grafana;
- heatmap срабатываний по каждому батчу: `OK` / `ALERT`;
- таблица правил с текущими значениями;
- PromQL и ссылки на Prometheus/Grafana.

### Streamlit: модель

[![Streamlit — модель](docs/screenshots/06_streamlit_model.png)](docs/screenshots/06_streamlit_model.png)

Что показано:

- стратегия `HalvingRandomSearchCV`, CV F1 = 0.689;
- reference F1 = 0.715 и ROC AUC = 0.929;
- лучшие гиперпараметры CatBoost (`depth=5`, `iterations=400`,
  `learning_rate=0.058`, `l2_leaf_reg=3.85`);
- важность признаков;
- топ кандидатов Halving с CV F1 и рангами.

### Grafana: триггеры и качество

[![Grafana — верхняя часть](docs/screenshots/07_grafana_top.png)](docs/screenshots/07_grafana_top.png)

Что показано:

- панели триггеров `FIRING` / `OK` по F1, дрифту и fairness;
- текущая фаза `Комбинированный`;
- текущий F1 50.3% против reference 71.5%;
- gauge F1 и дрифта с порогами;
- графики F1/reference/ROC AUC, дрифта, fairness и F1 по полу.

[![Grafana — нижняя часть](docs/screenshots/08_grafana_lower.png)](docs/screenshots/08_grafana_lower.png)

Нижняя часть дашборда: F1 по группам sex, positive rate, target drift,
p-value таргета, падение F1 относительно reference, номер и размер
батча, подсказка «как читать».

### Prometheus: сработавшие алерты

[![Prometheus — алерты](docs/screenshots/09_prometheus_alerts.png)](docs/screenshots/09_prometheus_alerts.png)

Группа правил `hwm-model-quality`: `ModelF1Low` и `DataDriftHigh`
в статусе `FIRING`, `FairnessGapHigh` — `INACTIVE`. Это финальное
подтверждение пункта ТЗ «экспортировать F1 в Prometheus → настроить алерт».

## Презентация

[![Презентация проекта](docs/screenshots/01_streamlit_overview.png)](docs/HW_Monitoring_Presentation.pptx)

Готовая презентация: **[docs/HW_Monitoring_Presentation.pptx](docs/HW_Monitoring_Presentation.pptx)**

14 слайдов: мониторинг на одном экране, что реализовано, архитектура,
данные и модель, симуляция дрифта, Evidently, fairness, PSI vs p-value,
Prometheus/Grafana, триггеры, результаты, ограничения и ссылки.
Собирается скриптом `scripts/build_presentation.py`.

## Чек-лист сдачи

| № | Требование | Статус | Где посмотреть |
|---|------------|--------|----------------|
| 01 | Взять датасет | ✅ Adult Income, ~48.8k строк | `src/hwmon/data.py`, вкладка «Модель» |
| 02 | Обучить модель | ✅ CatBoost + HalvingRandomSearchCV | скриншот `06_streamlit_model.png` |
| 03 | Сдвиг `age` на +5 | ✅ фаза `age_shift` | `01_streamlit_overview.png`, батч #1 |
| 03 | Изменить распределение классов | ✅ доля `>50K` снижена до 5% | `01_streamlit_overview.png`, батч #2–3 |
| 04 | Запустить Evidently и найти дрифт | ✅ 11/12 признаков + target drift, HTML-отчёт | `02_streamlit_drift.png`, `03_evidently_report.png` |
| 05 | Посчитать fairness по `sex` | ✅ DP diff / EO diff и метрики по группам | `04_streamlit_fairness.png` |
| 06 | Экспортировать F1 в Prometheus | ✅ Pushgateway → Prometheus | `05_streamlit_triggers.png`, `07_grafana_top.png` |
| 06 | Настроить алерт | ✅ `ModelF1Low`, `DataDriftHigh`, `FairnessGapHigh` | `09_prometheus_alerts.png` |
| Доп. | Top-5 PSI | ✅ размер эффекта, а не только p-value | `10_streamlit_overview_lower.png` |
| Доп. | Disparate Impact (DI) | ✅ отношение selection rate по группам | `04_streamlit_fairness.png` |
| Доп. | Model Card + Runbook | ✅ паспорт модели и регламент реакции | `docs/MODEL_CARD.md`, `docs/RUNBOOK.md` |
| Доп. | Презентация | ✅ 14 слайдов | `docs/HW_Monitoring_Presentation.pptx` |

Все шесть пунктов задания выполнены. Дополнительно сделаны Streamlit- и
Grafana-дашборды, heatmap триггеров, сравнение reference/current,
Top-5 PSI, DI, live-статусы Prometheus, Model Card, Runbook и unit-тесты.

## Документация

- [Model Card](docs/MODEL_CARD.md) — назначение, данные, качество,
  ограничения, fairness и политика мониторинга.
- [Runbook](docs/RUNBOOK.md) — что делать при `ModelF1Low`,
  `DataDriftHigh` и `FairnessGapHigh`.
- [Презентация](docs/HW_Monitoring_Presentation.pptx) — 14 слайдов
  с архитектурой, скриншотами и результатами.
- [README](README.md) — запуск, метрики, пороги и скриншоты.

## Как воспроизвести дрифт и алерт

### Короткий прогон (4 батча)

1. Запустите Docker и создайте батчи:

   ```powershell
   docker compose up -d
   .\.venv\Scripts\python.exe -m hwmon.simulate --batches 4
   ```

   Пайплайн по кругу создаёт батчи: `clean` → `age_shift` → `label_shift` →
   `combined` → снова `clean` и т.д.

2. В Streamlit на вкладке **«Дрифт (Evidently)»** видно, какие признаки
   поехали. На вкладке **«Обзор»** — падение F1 и рост доли дрифта.

3. В Prometheus (`/alerts`) и Grafana появляется **FIRING** для
   `ModelF1Low` и/или `DataDriftHigh`, потому что сдвиг таргета роняет F1
   ниже 0.68, а сдвиг `age` увеличивает долю дрифтующих признаков.

4. Кнопка **«Сгенерировать батч»** в сайдбаре делает то же самое без CLI.

Ожидаемая картина короткого прогона:

| Батч | Фаза | F1 | Доля дрифта | Target drift | Комментарий |
|------|------|----|-------------|--------------|-------------|
| 0 | `clean` | ~0.72 | 0% | нет | норма, алертов нет |
| 1 | `age_shift` | ~0.71 | ~25% | нет | Evidently ловит сдвиг `age` |
| 2 | `label_shift` | ~0.50 | ~92% | да | F1 ниже порога → `ModelF1Low` |
| 3 | `combined` | ~0.52 | ~92% | да | дрифт и падение качества вместе |

### Длинная демо-история (30 дней)

Чтобы графики выглядели как долго работающий сервис:

```powershell
# 1. Сгенерировать 30 батчей с датами за последние 30 дней
.\.venv\Scripts\python.exe -m hwmon.demo_history --days 30

# 2. Заполнить историю Prometheus (нужен остановленный Prometheus)
docker compose stop prometheus
.\.venv\Scripts\python.exe scripts\backfill_prometheus.py --clean --build
docker compose up -d

# 3. Отправить последний батч как live-метрики
.\.venv\Scripts\python.exe -m hwmon.demo_history --push-only
```

В истории 30 батчей и несколько эпизодов дрифта: 12 срабатываний правил
(6 по F1 и 6 по дрифту), 2 активных алерта на последнем батче. Grafana
показывает 30 дней, Streamlit — всю историю и текущее состояние.

Сброс истории батчей:

```powershell
.\.venv\Scripts\python.exe -m hwmon.simulate --reset
```

## CLI

```powershell
# обучение
python -m hwmon.train              # полный подбор
python -m hwmon.train --quick      # быстрая проверка пайплайна

# симуляция
python -m hwmon.simulate --batches 4               # авто-цикл фаз
python -m hwmon.simulate --phase label_shift       # конкретная фаза
python -m hwmon.simulate --size 5000 --batches 2   # размер батча
python -m hwmon.simulate --interval 8              # пауза между батчами для Prometheus
python -m hwmon.simulate --no-push                 # без Prometheus
python -m hwmon.simulate --reset                   # очистить батчи

# длинная демо-история
python -m hwmon.demo_history --days 30             # 30 батчей за 30 дней
python -m hwmon.demo_history --push-only           # отправить последний батч
```

## Метрики в Prometheus

| Метрика | Смысл |
|---------|-------|
| `hwm_f1` | F1 на последнем батче |
| `hwm_precision`, `hwm_recall`, `hwm_roc_auc`, `hwm_accuracy` | остальные метрики качества |
| `hwm_drift_share` | доля признаков с дрифтом |
| `hwm_dataset_drift` | 1, если Evidently признал дрифт датасета |
| `hwm_target_drift` | 1, если Evidently нашёл дрифт таргета `income` |
| `hwm_target_drift_pvalue` | p-value теста дрифта таргета |
| `hwm_target_positive_rate` | доля `>50K` в батче |
| `hwm_dp_diff`, `hwm_eo_diff` | разрывы fairness по `sex` |
| `hwm_f1_by_sex{sex="Female"}` / `{sex="Male"}` | F1 по группам |
| `hwm_batch_id`, `hwm_batch_rows` | номер и размер батча |
| `hwm_phase_id` | фаза: 0 clean, 1 age_shift, 2 label_shift, 3 combined |
| `hwm_reference_f1`, `hwm_f1_gap` | F1 на reference и падение относительно него |
| `hwm_alert_f1`, `hwm_alert_drift`, `hwm_alert_fairness` | 1, если соответствующий триггер сработал |

Пороги (дублируются в `src/hwmon/config.py` и `monitoring/prometheus/alerts.yml`):

- `hwm_f1 < 0.68` → `ModelF1Low` (critical);
- `hwm_drift_share > 0.30` → `DataDriftHigh` (warning);
- `hwm_dp_diff > 0.20` → `FairnessGapHigh` (warning).

Pushgateway хранит только последнее значение, поэтому история в Prometheus
появляется по мере скрейпов (интервал 5 секунд). Если батчи создавались без
запущенного Docker, просто создайте новый батч после `docker compose up -d`.

## Настройки через переменные окружения

| Переменная | По умолчанию |
|------------|--------------|
| `HWM_DATA_DIR` | `./data` |
| `HWM_ARTIFACT_DIR` | `./artifacts` |
| `HWM_DB_PATH` | `./data/monitoring.db` |
| `HWM_PUSHGATEWAY_URL` | `http://localhost:9091` |
| `HWM_PROMETHEUS_URL` | `http://localhost:9090` |
| `HWM_GRAFANA_URL` | `http://localhost:3000` |

## Если что-то не работает

- **Grafana долго не открывается.** При первом старте контейнер выполняет
  миграции базы, на Windows это может занять 3–5 минут. Проверьте
  `docker compose logs -f grafana` и дождитесь строки про HTTP server.
- **Grafana пустая, хотя батчи есть.** Prometheus не мог получить метрики,
  потому что Pushgateway ещё не был запущен. Выполните `docker compose up -d`
  и создайте батч ещё раз (кнопка в сайдбаре или `simulate --batches 1`).
- **OpenML недоступен.** `data.py` автоматически скачает датасет с UCI.
- **Порты заняты.** Освободите 3000, 8501, 9090, 9091 или поменяйте
  маппинг в `docker-compose.yml` и переменные `HWM_*_URL`.
- **PowerShell показывает красный текст с логами.** Это обычный `stderr`
  от Python-логирования, а не ошибка: команда завершается успешно.

## Что не попадает в git

В репозиторий **не коммитятся** сгенерированные и локальные файлы:

| Путь / шаблон | Почему |
|---------------|--------|
| `.venv/` | локальное виртуальное окружение |
| `data/` | скачанный датасет, `monitoring.db` и снимки батчей |
| `artifacts/` | обученная модель `.cbm`, метаданные и HTML-отчёты Evidently |
| `monitoring/prometheus-data/` | TSDB-блоки Prometheus для backfill |
| `*.db`, `*.db-wal`, `*.db-shm` | локальная база мониторинга |
| `__pycache__/`, `*.egg-info/`, `.pytest_cache/` | кэш Python и сборки |
| `.env`, `.streamlit/secrets.toml` | секреты и локальные настройки |
| `*.log`, `.idea/`, `.vscode/`, `Thumbs.db` | логи и файлы IDE/ОС |
| `docs/private/` | личные/справочные материалы, включая `Преза_23.11.pdf` |

В репозиторий **попадают**: исходники `src/`, дашборд `app/`, конфиги
Prometheus/Grafana, Docker Compose, тесты, README и скриншоты
`docs/screenshots/`. Полный список — в `.gitignore`.

Коммиты делаем на английском языке, например:
`feat: add Evidently drift report`, `fix: align Grafana trigger panels`.

## Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Покрыты: применение дрифта, расчёт fairness, сохранение/чтение батчей.
Обучение и скачивание датасета в тестах не выполняются — это медленные
сетевые операции.

## Что важно знать про реализацию

- **Данные.** `fetch_openml("adult", version=2)`; если OpenML недоступен,
  автоматически скачивается версия с UCI. Пропуски `?` в категориальных
  признаках заменяются на `unknown` — CatBoost так их принимает.
- **Признаки.** Удалены `fnlwgt` и `education` (дубль `education-num`).
  Остались 5 числовых и 7 категориальных признаков, включая `sex` и `race`.
- **Сплит.** 60/20/20 со стратификацией. `reference` — эталон для Evidently,
  `stream` — источник текущих батчей.
- **Дрифт.** `age_shift` прибавляет 5 лет с обрезкой в диапазон 17–90;
  `label_shift` пересемплирует батч до 5% положительного класса (редкое
  событие); `combined` применяет оба преобразования.
- **Снимки батчей.** Каждый батч сохраняется в `data/batches/batch_XXX.csv`,
  поэтому дашборд может показать распределения reference и current, а не
  только готовые метрики.
- **Fairness.** `Fairlearn MetricFrame` + `demographic_parity_difference` +
  `equalized_odds_difference`; группы — `Male` / `Female`.
- **Fairness-метрики считаются на текущем батче**, поэтому при сильном
  дисбалансе групп значение может шуметь. Для учебной демонстрации батча
  в 2500 строк достаточно.
- **HalvingRandomSearchCV** использует `resource="n_samples"`: сначала
  12 кандидатов на 4000 строках, затем лучшая треть на 12000, затем
  финалисты на 18000. Это дешевле полного перебора и заметно быстрее
  `GridSearchCV`.
