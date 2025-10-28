#!/bin/bash

# Setup script for Stock Market Prediction Project
# Author: Shivank Goel

echo "🚀 Setting up Stock Market Prediction Environment"
echo "================================================="

# Get the script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Step 1: Create virtual environment
echo "1️⃣ Creating virtual environment..."
if [ -d "stock_env" ]; then
    echo "✅ Virtual environment already exists"
else
    python3 -m venv stock_env
    echo "✅ Virtual environment created"
fi

# Step 2: Activate virtual environment
echo "2️⃣ Activating virtual environment..."
source stock_env/bin/activate

# Step 3: Upgrade pip
echo "3️⃣ Upgrading pip..."
pip install --upgrade pip

# Step 4: Install dependencies
echo "4️⃣ Installing Python packages..."
pip install -r requirements.txt

# Step 5: Test the setup
echo "5️⃣ Testing the setup..."
cd src
python test_setup.py

echo ""
echo "🎉 Setup completed successfully!"
echo "================================================="
echo "To run the stock prediction:"
echo "  ./run_prediction.sh"
echo ""
echo "Or manually:"
echo "  source stock_env/bin/activate"
echo "  cd src"
echo "  python stock_prediction.py"
echo "================================================="
