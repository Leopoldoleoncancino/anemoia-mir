@echo off
REM AnemoiaMIR — Lanzador rápido para analizar Plastic Love y sus remixes en Windows 11 + RTX 3060
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\anemoia-mir.exe" (
    echo [ERROR] No se encontro el entorno .venv. Ejecuta primero:
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup_win11_3060.ps1
    pause
    exit /b 1
)

echo === AnemoiaMIR: Ejecutando lote de Plastic Love (configs\corpus_plastic_love.yaml) ===
".venv\Scripts\anemoia-mir.exe" batch --manifest configs\corpus_plastic_love.yaml --out outputs\corpus_plastic_love --mode full -v

echo.
echo [FIN] Revisa outputs\corpus_plastic_love\
pause
