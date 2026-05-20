#!/bin/bash
# Biometric Voting System - Unix/Linux/macOS Launcher
# Run this script to start the voting system

echo "========================================================="
echo "  BIOMETRIC VOTING AUTHENTICATION SYSTEM LAUNCHER"
echo "========================================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://www.python.org/"
    exit 1
fi

echo "Detected Python:"
python3 --version
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo ""
    echo "Activating virtual environment..."
    source venv/bin/activate
    echo ""
    echo "Installing dependencies..."
    pip install -r requirements.txt
else
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Check if Zilliz credentials are configured
echo ""
echo "========================================================="
echo "  CONFIGURATION CHECK"
echo "========================================================="
echo ""

python3 -c "from config import MILVUS_URI, MILVUS_TOKEN; print('MILVUS_URI:', 'Configured' if MILVUS_URI != 'YOUR_ZILLIZ_URI' else 'NOT configured (using placeholder)'); print('MILVUS_TOKEN:', 'Configured' if MILVUS_TOKEN != 'YOUR_API_KEY' else 'NOT configured (using placeholder)')"

if [ $? -ne 0 ]; then
    echo ""
    echo "ERROR: Could not read configuration"
    echo "Please check config.py file"
    exit 1
fi

echo ""
echo "========================================================="
echo "  RUNNING SETUP VERIFICATION"
echo "========================================================="
echo ""

python3 setup.py

if [ $? -ne 0 ]; then
    echo ""
    echo "Setup verification found issues"
    echo "Please resolve them before running the system"
    exit 1
fi

echo ""
echo "========================================================="
echo "  STARTING BIOMETRIC VOTING SYSTEM"
echo "========================================================="
echo ""

python3 biometric_voting_system.py
