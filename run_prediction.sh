#!/bin/bash

# Stock Market Prediction Runner Script
# Author: Shivank Goel

echo "🚀 Stock Market Prediction using LSTM"
echo "======================================"

# Navigate to the project directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check if virtual environment exists
if [ ! -d "stock_env" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run the setup first:"
    echo "  python3 -m venv stock_env"
    echo "  source stock_env/bin/activate"
    echo "  pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source stock_env/bin/activate

# Check if packages are installed
echo "🔍 Checking dependencies..."
python -c "import numpy, pandas, matplotlib, sklearn, tensorflow, requests" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Dependencies not installed!"
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Navigate to src directory and run the prediction
echo "📊 Running stock prediction..."
cd src
python stock_prediction.py

echo "✅ Prediction complete!"
echo "Check the data/ and models/ folders for outputs."
