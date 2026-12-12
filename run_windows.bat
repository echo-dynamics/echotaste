@echo off
chcp 65001 >nul
title EchoTaste v4.3 Local Launcher
cd /d "%~dp0"

echo ============================================================
echo   EchoTaste v4.3 - One-Click Windows Local Launcher
echo ============================================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.10+ was not found in PATH.
    echo Please install Python from https://www.python.org/downloads/
    echo and make sure to check "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/3] Creating virtual environment ^(.venv^)...
    python -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo [2/3] Checking and installing required packages...
python -m pip install --upgrade pip >nul 2>nul
python -m pip install -r requirements.txt

where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
    echo.
    echo [TIP] ffmpeg was not detected in PATH. WAV/FLAC work out of the box.
    echo       For full MP3/M4A support, run once: winget install Gyan.FFmpeg
    echo.
)

echo [3/3] Launching EchoTaste in your browser ^(http://localhost:8501^)...
echo       Close this window or press Ctrl+C to stop.
echo.
python -m streamlit run app.py
pause
