@echo off
REM Offline demo: no API keys needed. Double-click, then open http://localhost:8000
cd /d "%~dp0\.."
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
set ASR_PROVIDER=mock
set VLM_PROVIDER=mock
set TTS_PROVIDER=mock
set ACK_ENABLED=true
set TURN_DETECTOR=vad
python -m app
pause
