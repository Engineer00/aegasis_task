@echo off
REM Document Q&A API — no reload (avoids Windows multiprocessing issues). Uses py -3.12 or .venv.
cd /d "%~dp0"

set PY_CMD=py -3.12
if exist ".venv\Scripts\activate.bat" (
  call .venv\Scripts\activate.bat
  set PY_CMD=python
)

%PY_CMD% -c "import uvicorn" 2>nul
if errorlevel 1 (
  echo ERROR: uvicorn not found. Install deps with Python 3.12:
  echo   py -3.12 -m venv .venv
  echo   .venv\Scripts\activate
  echo   pip install -r requirements.txt
  pause
  exit /b 1
)

%PY_CMD% -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
