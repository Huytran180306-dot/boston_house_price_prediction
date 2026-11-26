@echo off
REM ==========================================================================
REM  Tao moi truong ao .venv va cai dat thu vien cho project (Windows)
REM  Cach dung: nhap dup vao file nay, hoac chay trong terminal VS Code:
REM      .\scripts\setup_env.bat
REM ==========================================================================
setlocal
cd /d "%~dp0.."

REM Uu tien Python 3.12 qua trinh khoi chay "py"; neu khong co thi dung "python"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 (
    set "PY=py -3"
    py -3.12 -c "pass" >nul 2>nul
    if not errorlevel 1 set "PY=py -3.12"
)
echo [1/3] Trinh thong dich: %PY%

if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Tao moi truong ao .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :error
) else (
    echo [2/3] Da co .venv - bo qua buoc tao moi.
)

echo [3/3] Cai dat thu vien tu requirements.txt (lan dau mat vai phut) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo [OK] Cai dat xong. Chay thu pipeline:  .\.venv\Scripts\python.exe main.py
goto :end

:error
echo.
echo [LOI] Cai dat that bai - xem thong bao loi o tren.
endlocal
exit /b 1

:end
endlocal
