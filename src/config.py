"""
Configuration file for Stock Market Prediction
Author: Shivank Goel
"""

import os

# Alpha Vantage API Configuration
ALPHA_VANTAGE_API_KEY = "TC0ZTL4O0V47CHHH"
ALPHA_VANTAGE_BASE_URL = "https://www.alphavantage.co/query"

# Model Configuration
DEFAULT_SYMBOL = "AAPL"
DEFAULT_INTERVAL = "60min"
TIME_STEPS = 60
TRAIN_TEST_SPLIT = 0.8

# Model Architecture
LSTM_UNITS_1 = 50
LSTM_UNITS_2 = 50
DENSE_UNITS = 25
DROPOUT_RATE = 0.2

# Training Configuration
EPOCHS = 50
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 5

# Paths
MODELS_DIR = "models"
DATA_DIR = "data"

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
