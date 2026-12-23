@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   Football Intelligence Hub (Local-First)
echo ==================================================

set "PYTHON_BIN="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_BIN=.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul && set "PYTHON_BIN=py -3"
    if not defined PYTHON_BIN (
        where python >nul 2>nul && set "PYTHON_BIN=python"
    )
)

if not defined PYTHON_BIN (
    echo [ERRO] Python 3.11+ nao encontrado no computador.
    echo Instale em https://www.python.org/downloads/ marcando "Add Python to PATH".
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
%PYTHON_BIN% -m football_hub %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [AVISO] Encerrado com codigo %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%
