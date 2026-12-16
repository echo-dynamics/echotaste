@echo off
chcp 65001 >nul
title EchoTaste v4.7
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [EchoTaste v4.7] Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo [EchoTaste v4.7] Starting Streamlit Web App...
.venv\Scripts\streamlit.exe run app.py
pause
