@echo off
chcp 65001 >nul
pushd "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto run_app

set "BASE_PY="
for %%P in ("py -3.13" "py -3.12" "py -3.11" "py -3.10" "py -3" "python") do (
    if not defined BASE_PY (
        %%~P -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if not errorlevel 1 set "BASE_PY=%%~P"
    )
)

if not defined BASE_PY (
    echo [HATA] Python 3.10 veya uzeri bulunamadi.
    echo Lutfen https://www.python.org/downloads/ adresinden Python 3.10-3.13 kurun.
    echo Kurulum sirasinda "Add python.exe to PATH" secenegini isaretleyin.
    pause
    popd
    exit /b 1
)

echo [1/2] Sanal ortam olusturuluyor (.venv)...
%BASE_PY% -m venv .venv
if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    pause
    popd
    exit /b 1
)

echo [2/2] Gerekli paketler kuruluyor (requirements.txt)...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [HATA] Paket kurulumu basarisiz oldu.
    echo Python 3.15+ kullaniyorsaniz PySide6-Essentials icin Python 3.10-3.13 deneyin.
    pause
    popd
    exit /b 1
)

:run_app
"%VENV_PY%" "%~dp0run.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [HATA] STADEL cikis kodu: %EXIT_CODE%
    pause
)
popd
exit /b %EXIT_CODE%
