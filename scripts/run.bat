@echo off
REM Real mode: reads your keys from .env. Double-click, then open http://localhost:8000
cd /d "%~dp0\.."
if not exist .env (
  echo No .env file yet: copy .env.example to .env and paste your keys first.
  pause
  exit /b 1
)
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
python -m scripts.check_providers
python -m app
pause
