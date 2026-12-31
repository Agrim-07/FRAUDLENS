@echo off
rem Starts the whole project: Python environment, model, server and dashboard.
setlocal
title FraudLens
cd /d "%~dp0"
set "VENV_PYTHON=.venv\Scripts\python.exe"
set "INSTALLED=.venv\installed-pyproject.toml"

rem Ready from an earlier start? Then skip the installation.
if not exist "%VENV_PYTHON%" goto find_python
"%VENV_PYTHON%" -c "import fraudlens.cli" >nul 2>&1
if errorlevel 1 goto find_python
fc /b pyproject.toml "%INSTALLED%" >nul 2>&1
if errorlevel 1 goto find_python
goto start

:find_python
set "CHECK=import sys; sys.exit(sys.version_info < (3, 12))"
set "PY=py -3.13"
%PY% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
set "PY=py -3.12"
%PY% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
set "PY=py -3"
%PY% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
set "PY=python"
%PY% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto install
echo Python 3.12 or newer was not found.
echo Install it from https://www.python.org/downloads/ and start this file again.
goto failed

:install
echo First start: installing FraudLens. This needs internet and takes a few minutes.
%PY% -m venv --clear .venv
if errorlevel 1 goto failed
"%VENV_PYTHON%" -m pip install --disable-pip-version-check -e ".[dev]"
if errorlevel 1 goto failed
copy /y pyproject.toml "%INSTALLED%" >nul

:start
"%VENV_PYTHON%" -m fraudlens start
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo FraudLens did not start. The reason is in the lines above.
pause
exit /b 1
