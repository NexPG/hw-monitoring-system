# Скрипт быстрого запуска демо (Windows / PowerShell).
# Использование: powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Создаю виртуальное окружение .venv…" -ForegroundColor Cyan
    py -3 -m venv .venv
    & $python -m pip install --upgrade pip
}

Write-Host "Устанавливаю зависимости…" -ForegroundColor Cyan
& $python -m pip install -r requirements.txt
& $python -m pip install -e .

if (-not (Test-Path (Join-Path $root "artifacts\model.cbm"))) {
    Write-Host "Обучаю модель (это займёт несколько минут)…" -ForegroundColor Cyan
    & $python -m hwmon.train
}

Write-Host "Поднимаю Prometheus, Pushgateway и Grafana…" -ForegroundColor Cyan
docker compose up -d

Write-Host "Жду готовности Pushgateway…" -ForegroundColor Cyan
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        Invoke-WebRequest "http://localhost:9091/-/ready" -UseBasicParsing -TimeoutSec 2 | Out-Null
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $ready) {
    Write-Warning "Pushgateway не ответил за 30 секунд. Метрики могут не дойти до Grafana."
}

Write-Host "Создаю батчи с дрифтом…" -ForegroundColor Cyan
& $python -m hwmon.simulate --batches 4

Write-Host ""
Write-Host "Готово. Открываю дашборд: http://localhost:8501" -ForegroundColor Green
Write-Host "Grafana: http://localhost:3000 | Prometheus: http://localhost:9090" -ForegroundColor Green
& $python -m streamlit run app/dashboard.py
