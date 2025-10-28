# Stock Market Prediction using LSTM

A machine learning project that predicts stock market trends using Long Short-Term Memory (LSTM) neural networks and real-time data from the Alpha Vantage API.

## Author
**Shivank Goel**

## Description
This project forecasts stock market trends using LSTM neural networks trained on historical stock price data. It fetches real-time stock data from the Alpha Vantage API, preprocesses it, trains an LSTM model, and provides predictions with visualizations.

## Features
- 📈 Real-time stock data fetching from Alpha Vantage API
- 🧠 LSTM neural network for time series prediction
- 📊 Data preprocessing and normalization
- 📉 Prediction visualization and performance metrics
- 💾 Model saving and data persistence
- ⚙️ Configurable parameters for different stocks and intervals

## Project Structure
```
TimeSeriesML/
│
├── src/
│   ├── stock_prediction.py    # Main prediction script
│   ├── config.py              # Configuration settings
│   └── test_setup.py          # Environment verification
│
├── models/                    # Saved trained models
├── data/                      # Historical data and plots
├── stock_env/                 # Python virtual environment
├── requirements.txt           # Python dependencies
├── setup.sh                   # Automated setup script
├── run_prediction.sh          # Easy run script
├── README.md                  # Project documentation
└── .gitignore                # Git ignore patterns
```

## Setup Instructions

### Prerequisites
- Python 3.8 or higher
- Alpha Vantage API key (free at https://www.alphavantage.co/support/#api-key)

### 1. Clone the Repository
```bash
git clone https://github.com/Shivank-goel/TimeSeriesML.git
cd TimeSeriesML
```

### 2. Quick Setup (Automated)
```bash
# Run the automated setup script
./setup.sh
```

### 3. Manual Setup (Alternative)
```bash
# Create virtual environment
python3 -m venv stock_env

# Activate virtual environment
source stock_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Configure API Key
The API key is already configured in `src/config.py` with the provided key: `TC0ZTL4O0V47CHHH`
If you want to use your own API key, edit the file:
```python
ALPHA_VANTAGE_API_KEY = "YOUR_API_KEY_HERE"
```

### 5. Run the Prediction
```bash
# Quick run (automated)
./run_prediction.sh

# Or manually
source stock_env/bin/activate
cd src
python stock_prediction.py

# Test the setup
cd src
python test_setup.py
```

## Usage

### Basic Usage
The script will predict AAPL stock prices by default. To run:
```bash
cd src
python stock_prediction.py
```

### Customize Stock Symbol and Interval
Edit the bottom of `stock_prediction.py`:
```python
if __name__ == "__main__":
    symbol = "TSLA"      # Change to any stock symbol
    interval = "30min"   # Options: 1min, 5min, 15min, 30min, 60min
    
    main(symbol, interval)
```

### Configuration Options
Edit `src/config.py` to modify:
- Model architecture (LSTM units, dropout rate)
- Training parameters (epochs, batch size)
- Time steps for prediction
- Train/test split ratio

## Model Architecture
- **Input Layer**: Time series sequences of stock prices
- **LSTM Layer 1**: 50 units with dropout (0.2)
- **LSTM Layer 2**: 50 units with dropout (0.2)
- **Dense Layer**: 25 units with ReLU activation
- **Output Layer**: 1 unit for price prediction

## Output
The script generates:
1. **Model Performance Metrics**:
   - Mean Squared Error (MSE)
   - Root Mean Squared Error (RMSE)
   - Mean Absolute Error (MAE)
   - Mean Absolute Percentage Error (MAPE)

2. **Visualizations**:
   - Actual vs Predicted stock prices plot
   - Saved as PNG in the `data/` folder

3. **Saved Files**:
   - Trained model (`.h5` format) in `models/` folder
   - Historical data (CSV format) in `data/` folder

## Example Output
```
==============================================================
STOCK MARKET PREDICTION USING LSTM
==============================================================
Symbol: AAPL
Interval: 60min
Time steps: 60
==============================================================

1. Fetching stock data...
Successfully fetched 2000 data points for AAPL

2. Preprocessing data...
Training data shape: (1540, 60, 1)
Testing data shape: (385, 60, 1)

3. Building LSTM model...
Model: "sequential"
...

==================================================
PREDICTION METRICS
==================================================
Mean Squared Error (MSE): 2.4567
Root Mean Squared Error (RMSE): 1.5674
Mean Absolute Error (MAE): 1.2345
Mean Absolute Percentage Error (MAPE): 0.89%
==================================================
```

## Dependencies
- **numpy**: Numerical computations
- **pandas**: Data manipulation and analysis
- **matplotlib**: Data visualization
- **scikit-learn**: Data preprocessing
- **tensorflow**: Neural network framework
- **requests**: HTTP requests for API calls

## API Limits
- Alpha Vantage free tier: 5 API requests per minute, 500 per day
- For higher usage, consider upgrading to premium

## Troubleshooting

### Common Issues
1. **API Key Error**: Ensure your API key is valid and properly set in `config.py`
2. **Import Errors**: Make sure the virtual environment is activated and dependencies are installed
3. **Data Fetching Issues**: Check internet connection and API limits

### Virtual Environment Issues
If virtual environment activation fails:
```bash
# Remove existing environment
rm -rf stock_env

# Create new environment
python3 -m venv stock_env
source stock_env/bin/activate
pip install -r requirements.txt
```

## Future Enhancements
- [ ] Support for multiple stock symbols
- [ ] Real-time prediction updates
- [ ] Web interface using Flask/Streamlit
- [ ] Additional technical indicators
- [ ] Model comparison (LSTM vs GRU vs Transformer)
- [ ] Portfolio optimization features

## Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License
This project is licensed under the MIT License.

## Contact
**Shivank Goel**
- GitHub: [@Shivank-goel](https://github.com/Shivank-goel)

## Disclaimer
This project is for educational purposes only. Stock market predictions should not be used as the sole basis for investment decisions. Always consult with financial advisors before making investment choices.
