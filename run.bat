@echo off
REM Biometric Voting System - Windows Batch Launcher
REM Run this script to start the voting system

setlocal enabledelayedexpansion

echo =========================================================
echo   BIOMETRIC VOTING AUTHENTICATION SYSTEM LAUNCHER
echo =========================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo Detected Python:
python --version
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo.
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
    echo.
    echo Installing dependencies...
    pip install -r requirements.txt
) else (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Check if Zilliz credentials are configured
echo.
echo =========================================================
echo   CONFIGURATION CHECK
echo =========================================================
echo.

python -c "from config import MILVUS_URI, MILVUS_TOKEN; print('MILVUS_URI:', 'Configured' if MILVUS_URI != 'YOUR_ZILLIZ_URI' else 'NOT configured (using placeholder)'); print('MILVUS_TOKEN:', 'Configured' if MILVUS_TOKEN != 'YOUR_API_KEY' else 'NOT configured (using placeholder)')"

if errorlevel 1 (
    echo.
    echo ERROR: Could not read configuration
    echo Please check config.py file
    pause
    exit /b 1
)

echo.
echo =========================================================
echo   RUNNING SETUP VERIFICATION
echo =========================================================
echo.

python setup.py

if errorlevel 1 (
    echo.
    echo Setup verification found issues
    echo Please resolve them before running the system
    pause
    exit /b 1
)

echo.
echo =========================================================
echo   STARTING BIOMETRIC VOTING SYSTEM
echo =========================================================
echo.

python biometric_voting_system.py

pause
