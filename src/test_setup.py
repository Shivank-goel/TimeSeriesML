#!/usr/bin/env python3
"""
Test script to verify the stock prediction environment setup
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test that all required packages can be imported"""
    try:
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from sklearn.preprocessing import MinMaxScaler
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        import requests
        from config import ALPHA_VANTAGE_API_KEY, ALPHA_VANTAGE_BASE_URL
        
        print("✅ All imports successful!")
        print(f"✅ API Key configured: {ALPHA_VANTAGE_API_KEY[:10]}...")
        print(f"✅ NumPy version: {np.__version__}")
        print(f"✅ Pandas version: {pd.__version__}")
        print(f"✅ TensorFlow version: {tf.__version__}" if 'tf' in locals() else "✅ TensorFlow imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_api_connection():
    """Test connection to Alpha Vantage API"""
    try:
        import requests
        from config import ALPHA_VANTAGE_API_KEY, ALPHA_VANTAGE_BASE_URL
        
        # Test with a simple query
        test_url = f"{ALPHA_VANTAGE_BASE_URL}?function=TIME_SERIES_INTRADAY&symbol=AAPL&interval=60min&apikey={ALPHA_VANTAGE_API_KEY}&outputsize=compact"
        
        print("🔗 Testing API connection...")
        response = requests.get(test_url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if "Error Message" in data:
                print(f"❌ API Error: {data['Error Message']}")
                return False
            elif "Note" in data:
                print(f"⚠️  API Rate Limit: {data['Note']}")
                return True
            elif "Time Series (60min)" in data:
                print("✅ API connection successful!")
                return True
            else:
                print(f"⚠️  Unexpected API response: {list(data.keys())}")
                return True
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ API connection error: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Testing Stock Prediction Environment Setup")
    print("=" * 50)
    
    # Test imports
    print("\n1. Testing package imports...")
    import_success = test_imports()
    
    # Test API connection
    print("\n2. Testing API connection...")
    api_success = test_api_connection()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 SETUP VERIFICATION SUMMARY")
    print("=" * 50)
    print(f"✅ Package Imports: {'PASSED' if import_success else 'FAILED'}")
    print(f"✅ API Connection: {'PASSED' if api_success else 'FAILED'}")
    
    if import_success and api_success:
        print("\n🎉 Environment setup is complete and ready!")
        print("🚀 You can now run: python stock_prediction.py")
    else:
        print("\n⚠️  Some issues were found. Please check the errors above.")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
