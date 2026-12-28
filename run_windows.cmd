@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
title ReliMarkov 3.0
echo 1. Creator ranking example (2.1)
echo 2. Local KuaiRand-1K data
echo 3. Transition sparsity audit only (no model)
echo 4. Adaptive tag ranking example (3.0, no dataset)
set "MODULE=relimarkov"
choice /C 1234 /M "Select one"
if errorlevel 5 goto fail
if errorlevel 4 goto adaptive
if errorlevel 3 goto audit
if errorlevel 2 goto data
set "MODE=demo"
goto python
:adaptive
set "MODE=adaptive"
goto python
:audit
set "MODULE=relimarkov.sparsity"
:data
set "MODE=real"
set "DATA=%CD%\data"

if not "%~1"=="" set "DATA=%~f1"
if exist "%DATA%\video_features_basic_1k.csv" goto python
if exist "%DATA%\item_features_mapped.csv" goto python
set /p "DATA=Paste the path to the folder with your KuaiRand CSVs: "
set "DATA=%DATA:"=%"
if not exist "%DATA%\video_features_basic_1k.csv" if not exist "%DATA%\item_features_mapped.csv" goto fail
:python
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import numpy,pandas" >nul 2>&1
if errorlevel 1 (
    echo Installing NumPy and pandas into the local virtual environment.
    "%PY%" -m pip install "numpy>=1.26,<3" "pandas>=2.2,<4"
    if errorlevel 1 goto fail
)
if "%MODE%"=="adaptive" (
    "%PY%" -u -m relimarkov.adaptive_demo
) else if "%MODE%"=="demo" (
    "%PY%" -u -m relimarkov --demo
) else (
    if exist "%DATA%\video_features_basic_1k.csv" (
        "%PY%" -u -m %MODULE% --data "%DATA%"
    ) else (
        "%PY%" -u -m %MODULE% --data "%DATA%" --metadata "%DATA%\item_features_mapped.csv"
    )
)
if errorlevel 1 goto fail
echo Finished.
pause
exit /b 0
:fail
echo Check the message above, your Python installation and the CSV folder.
pause
exit /b 1
