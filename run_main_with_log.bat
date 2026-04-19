@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM --- Always run from repo root (where this .bat lives) ---
cd /d "%~dp0"

REM --- Auto-activate venv if it exists ---
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"

REM --- Ask experiment name (default: baseline) ---
:ASK_EXP
set "EXP="
set /p EXP=Enter experiment folder name under runs\ (default: baseline): 
if "%EXP%"=="" set "EXP=baseline"

REM --- Validate folder name via PowerShell GetInvalidFileNameChars() ---
powershell -NoProfile -Command "$n='%EXP%'; $bad=[IO.Path]::GetInvalidFileNameChars(); if($n.IndexOfAny($bad) -ge 0){exit 1}else{exit 0}"
if errorlevel 1 (
  echo [ERROR] Invalid folder name. Use only letters/numbers/underscore/dash, e.g. baseline, exp_baseline1, energykg_v1
  goto ASK_EXP
)

REM --- Ask scenario id (default: sample) ---
:ASK_SCENARIO
set "SCENARIO="
set /p SCENARIO=Enter scenario id under config\scenarios\ (default: sample): 
if "%SCENARIO%"=="" set "SCENARIO=sample"

if not exist "%~dp0config\scenarios\%SCENARIO%.json" (
  echo [ERROR] Scenario file not found: config\scenarios\%SCENARIO%.json
  echo         Available scenarios:
  dir /b "%~dp0config\scenarios\*.json"
  goto ASK_SCENARIO
)

REM --- Build directories ---
set "RUN_DIR=%~dp0runs\%EXP%"
set "LOG_DIR=%RUN_DIR%\log"
set "FIG_DIR=%RUN_DIR%\fig"

if not exist "%RUN_DIR%" mkdir "%RUN_DIR%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if not exist "%FIG_DIR%" mkdir "%FIG_DIR%"

REM --- Timestamp for this run ---
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TS=%%T"

REM --- Warn if OPENAI_API_KEY is missing ---
if "%OPENAI_API_KEY%"=="" (
  echo [WARN] OPENAI_API_KEY is not set in this terminal session.
  echo        main.py may fail when it calls the API.
)

REM --- Tell main.py where to save outputs (models / figures / logs) ---
set "GENAI_DES_RUN_DIR=%RUN_DIR%"
set "GENAI_DES_FIG_DIR=%FIG_DIR%"
set "GENAI_DES_RUN_TS=%TS%"
set "GENAI_DES_SCENARIO=%SCENARIO%"

set "LOG_FILE=%LOG_DIR%\main_%EXP%_%TS%.log"
set "GENAI_DES_LOG_FILE=%LOG_FILE%"

REM --- Make Python output unbuffered (log will be realtime) ---
set "PYTHONUNBUFFERED=1"

echo ==========================================================
echo EXP      : %EXP%
echo SCENARIO : %SCENARIO%
echo RUN_DIR  : %RUN_DIR%
echo LOG_FILE : %LOG_FILE%
echo FIG_DIR  : %FIG_DIR%
echo ==========================================================

REM --- Run main.py (logging is done inside Python via tee) ---
python main.py

echo.
echo Done.
echo Log saved to: %LOG_FILE%
endlocal