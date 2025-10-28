"""
Stock Market Trend Prediction using LSTM
Author: Shivank Goel
Description: Forecasts stock market trends using LSTM and Alpha Vantage API data.
"""

# ==============================
# Import Libraries
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import requests
import os
import sys
from datetime import datetime

# Import configuration
from config import *

# ==============================
# Data Fetching Functions
# ==============================
def fetch_stock_data(symbol=DEFAULT_SYMBOL, interval=DEFAULT_INTERVAL):
    """
    Fetch stock data from Alpha Vantage API
    
    Args:
        symbol (str): Stock symbol (e.g., 'AAPL')
        interval (str): Time interval ('1min', '5min', '15min', '30min', '60min')
    
    Returns:
        pd.DataFrame: Stock price data
    """
    url = f"{ALPHA_VANTAGE_BASE_URL}?function=TIME_SERIES_INTRADAY&symbol={symbol}&interval={interval}&apikey={ALPHA_VANTAGE_API_KEY}&outputsize=full"
    
    try:
        response = requests.get(url)
        data = response.json()
        
        # Check for API errors
        if "Error Message" in data:
            raise ValueError(f"API Error: {data['Error Message']}")
        if "Note" in data:
            raise ValueError(f"API Limit: {data['Note']}")
        
        # Parse JSON to DataFrame
        time_series_key = f"Time Series ({interval})"
        if time_series_key not in data:
            raise ValueError(f"Time series data not found. Available keys: {list(data.keys())}")
        
        df = pd.DataFrame.from_dict(data[time_series_key], orient="index").astype(float)
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
        df = df[::-1]  # Reverse to chronological order
        df.index = pd.to_datetime(df.index)
        
        print(f"Successfully fetched {len(df)} data points for {symbol}")
        return df
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def save_data(df, symbol, interval):
    """Save fetched data to CSV file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{DATA_DIR}/{symbol}_{interval}_{timestamp}.csv"
    df.to_csv(filename)
    print(f"Data saved to {filename}")
    return filename

# ==============================
# Data Preprocessing Functions
# ==============================
def create_sequences(data, time_steps=TIME_STEPS):
    """
    Create time-series sequences for LSTM training
    
    Args:
        data (np.array): Scaled price data
        time_steps (int): Number of previous time steps to use for prediction
    
    Returns:
        tuple: (X, y) arrays for training
    """
    X, y = [], []
    for i in range(time_steps, len(data)):
        X.append(data[i-time_steps:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def preprocess_data(df):
    """
    Preprocess stock data for LSTM training
    
    Args:
        df (pd.DataFrame): Raw stock data
    
    Returns:
        tuple: Processed training and testing data
    """
    # Use closing prices for prediction
    close_prices = df["Close"].values.reshape(-1, 1)
    
    # Normalize data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)
    
    # Create time-series sequences
    X, y = create_sequences(scaled_data, TIME_STEPS)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Train-test split
    train_size = int(TRAIN_TEST_SPLIT * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, scaler

# ==============================
# Model Building Functions
# ==============================
def build_lstm_model(input_shape):
    """
    Build LSTM model architecture
    
    Args:
        input_shape (tuple): Shape of input data
    
    Returns:
        tensorflow.keras.Model: Compiled LSTM model
    """
    model = Sequential([
        LSTM(LSTM_UNITS_1, return_sequences=True, input_shape=input_shape),
        Dropout(DROPOUT_RATE),
        LSTM(LSTM_UNITS_2, return_sequences=False),
        Dropout(DROPOUT_RATE),
        Dense(DENSE_UNITS, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train, X_test, y_test):
    """
    Train the LSTM model with early stopping
    
    Args:
        model: Keras model
        X_train, y_train: Training data
        X_test, y_test: Testing data
    
    Returns:
        History object
    """
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=EARLY_STOPPING_PATIENCE, 
        restore_best_weights=True
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )
    
    return history

# ==============================
# Prediction and Visualization
# ==============================
def make_predictions(model, X_test, y_test, scaler):
    """
    Make predictions and inverse transform to original scale
    
    Args:
        model: Trained Keras model
        X_test, y_test: Test data
        scaler: MinMaxScaler used for normalization
    
    Returns:
        tuple: (predicted_prices, real_prices)
    """
    predictions = model.predict(X_test)
    predicted_prices = scaler.inverse_transform(predictions)
    real_prices = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    return predicted_prices, real_prices

def plot_predictions(predicted_prices, real_prices, symbol):
    """
    Plot actual vs predicted prices
    
    Args:
        predicted_prices (np.array): Model predictions
        real_prices (np.array): Actual prices
        symbol (str): Stock symbol
    """
    plt.figure(figsize=(12, 8))
    plt.plot(real_prices, color='black', label='Actual Price', linewidth=2)
    plt.plot(predicted_prices, color='green', label='Predicted Price', linewidth=2)
    plt.title(f"{symbol} Stock Price Prediction (LSTM)", fontsize=16)
    plt.xlabel("Time", fontsize=12)
    plt.ylabel("Price ($)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plot_filename = f"{DATA_DIR}/{symbol}_prediction_plot.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved as {plot_filename}")
    
    plt.show()

def calculate_metrics(predicted_prices, real_prices):
    """
    Calculate prediction accuracy metrics
    
    Args:
        predicted_prices (np.array): Model predictions
        real_prices (np.array): Actual prices
    """
    mse = np.mean((predicted_prices - real_prices) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predicted_prices - real_prices))
    mape = np.mean(np.abs((real_prices - predicted_prices) / real_prices)) * 100
    
    print("\n" + "="*50)
    print("PREDICTION METRICS")
    print("="*50)
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print("="*50)

# ==============================
# Main Execution Function
# ==============================
def main(symbol=DEFAULT_SYMBOL, interval=DEFAULT_INTERVAL):
    """
    Main function to execute the stock prediction pipeline
    
    Args:
        symbol (str): Stock symbol to predict
        interval (str): Time interval for data
    """
    print("="*60)
    print("STOCK MARKET PREDICTION USING LSTM")
    print("="*60)
    print(f"Symbol: {symbol}")
    print(f"Interval: {interval}")
    print(f"Time steps: {TIME_STEPS}")
    print("="*60)
    
    # Step 1: Fetch data
    print("\n1. Fetching stock data...")
    df = fetch_stock_data(symbol, interval)
    if df is None:
        print("Failed to fetch data. Exiting...")
        return
    
    # Save fetched data
    data_file = save_data(df, symbol, interval)
    print(f"Sample data:\n{df.head()}")
    
    # Step 2: Preprocess data
    print("\n2. Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # Step 3: Build model
    print("\n3. Building LSTM model...")
    model = build_lstm_model((X_train.shape[1], 1))
    model.summary()
    
    # Step 4: Train model
    print("\n4. Training model...")
    history = train_model(model, X_train, y_train, X_test, y_test)
    
    # Step 5: Make predictions
    print("\n5. Making predictions...")
    predicted_prices, real_prices = make_predictions(model, X_test, y_test, scaler)
    
    # Step 6: Calculate metrics
    calculate_metrics(predicted_prices, real_prices)
    
    # Step 7: Visualize results
    print("\n6. Creating visualization...")
    plot_predictions(predicted_prices, real_prices, symbol)
    
    # Step 8: Save model
    print("\n7. Saving model...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"{MODELS_DIR}/{symbol}_lstm_model_{timestamp}.h5"
    model.save(model_filename)
    print(f"Model saved as {model_filename}")
    
    print("\n" + "="*60)
    print("PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    # You can modify these parameters or pass them as command line arguments
    symbol = "AAPL"  # Change this to any stock symbol
    interval = "60min"  # Change interval as needed
    
    main(symbol, interval)
