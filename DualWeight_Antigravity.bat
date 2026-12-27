@echo off
chcp 65001 >nul
setlocal
title DualWeight Antigravity Studio

set "ROOT=%~dp0"
set "EXE=%ROOT%target\release\neuromod_agent.exe"
set "URL=http://127.0.0.1:8765"

if not exist "%EXE%" (
    echo [DualWeight] Не найден релизный бинарник: %EXE%
    echo [DualWeight] Выполни сборку: cargo build --release --offline
    pause
    exit /b 1
)

powershell -NoProfile -Command "try { Invoke-RestMethod -Uri '%URL%/api/status' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel% equ 0 (
    echo [DualWeight] Сервер уже запущен — открываю окно Antigravity Studio...
    goto :open_app
)

echo [DualWeight] Запускаю DualWeight Antigravity Studio (Qwen4 Vulkan + 64K SSD KV-Cache)...
start "DualWeight Engine" /min cmd /c "cd /d "%ROOT%" && "%EXE%" serve --qwen4 --port 8765"

echo [DualWeight] Жду прогрева модели на GPU (обычно 8-15 сек)...
for /L %%i in (1,1,90) do (
    powershell -NoProfile -Command "try { Invoke-RestMethod -Uri '%URL%/api/status' -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
    if not errorlevel 1 goto :open_app
    timeout /t 1 /nobreak >nul
)

echo [DualWeight] Сервер не ответил за 90 сек — проверь окно DualWeight Engine.
pause
exit /b 1

:open_app
set "EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if not exist "%EDGE%" set "EDGE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not exist "%CHROME%" set "CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe"

if exist "%EDGE%" (
    start "" "%EDGE%" --app=%URL% --window-size=1440,900
    exit /b 0
)
if exist "%CHROME%" (
    start "" "%CHROME%" --app=%URL% --window-size=1440,900
    exit /b 0
)
start "" %URL%
exit /b 0