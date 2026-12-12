@echo off
chcp 65001 >nul
title EchoTaste v4.2 Local Launcher
cd /d "%~dp0"

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.10+ not found. Install from https://www.python.org/downloads/
    echo         Make sure to check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"

echo [2/3] Installing requirements...
python -m pip install -r requirements.txt

echo [3/3] Launching EchoTaste (http://localhost:8501)...
python -m streamlit run app.py
pause
