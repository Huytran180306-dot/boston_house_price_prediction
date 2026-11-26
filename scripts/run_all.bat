@echo off
REM ==========================================================================
REM  Chay kiem thu + toan bo pipeline + du doan du lieu mau (Windows)
REM  Cach dung:  .\scripts\run_all.bat            (chay day du)
REM              .\scripts\run_all.bat --quick    (chay nhanh)
REM ==========================================================================
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"

if not exist ".venv\Scripts\python.exe" (
    echo Chua co moi truong .venv - hay chay .\scripts\setup_env.bat truoc.
    exit /b 1
)

echo ===== 1. Kiem thu (pytest) =====
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 exit /b 1

echo ===== 2. Pipeline hoc may =====
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 exit /b 1

echo ===== 3. Du doan du lieu mau =====
".venv\Scripts\python.exe" -m src.predict --input data\sample\sample_houses.csv --model all
endlocal
