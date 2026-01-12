# pip install numpy pandas matplotlib yfinance scikit-learn tensorflow

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

class StockPredictor:
    def __init__(self, symbol, period='5y'):
        """
        Initialize the stock predictor
        
        Parameters:
        symbol (str): Stock symbol (e.g., 'AAPL', 'GOOGL', 'TSLA')
        period (str): Time period for data ('1y', '2y', '5y', '10y', 'max')
        """
        self.symbol = symbol
        self.period = period
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.data = None
        self.features = None
        self.target = None
        
    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        print(f"Fetching data for {self.symbol}...")
        
        # Download stock data
        stock = yf.Ticker(self.symbol)
        self.data = stock.history(period=self.period)
        
        if self.data.empty:
            raise ValueError(f"No data found for symbol {self.symbol}")
            
        print(f"Data fetched: {len(self.data)} days")
        return self.data
    
    def create_features(self, lookback_days=60):
        """
        Create technical indicators and features for prediction
        
        Parameters:
        lookback_days (int): Number of days to look back for sequence features
        """
        df = self.data.copy()
        
        # Calculate technical indicators
        # Moving averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # RSI (Relative Strength Index)
        def calculate_rsi(prices, window=14):
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi
        
        df['RSI'] = calculate_rsi(df['Close'])
        
        # MACD (Moving Average Convergence Divergence)
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Price changes
        df['Price_Change'] = df['Close'].pct_change()
        df['High_Low_Ratio'] = df['High'] / df['Low']
        df['Open_Close_Ratio'] = df['Open'] / df['Close']
        
        # Volatility
        df['Volatility'] = df['Close'].rolling(window=20).std()
        
        # Select features for the model
        feature_columns = [
            'Open', 'High', 'Low', 'Volume',
            'MA_5', 'MA_20', 'MA_50',
            'RSI', 'MACD', 'MACD_Signal',
            'BB_Position', 'Volume_Ratio',
            'Price_Change', 'High_Low_Ratio', 'Open_Close_Ratio',
            'Volatility'
        ]
        
        # Drop rows with NaN values
        df = df.dropna()
        
        # Prepare features and target
        features = df[feature_columns].values
        target = df['Close'].values
        
        # Create sequences for time series prediction
        X, y = [], []
        for i in range(lookback_days, len(features)):
            X.append(features[i-lookback_days:i])
            y.append(target[i])
        
        self.features = np.array(X)
        self.target = np.array(y)
        
        print(f"Features shape: {self.features.shape}")
        print(f"Target shape: {self.target.shape}")
        
        return self.features, self.target
    
    def prepare_data(self, test_size=0.2):
        """Split and scale the data"""
        # Reshape features for scaling
        n_samples, n_timesteps, n_features = self.features.shape
        features_reshaped = self.features.reshape(-1, n_features)
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features_reshaped)
        self.features = features_scaled.reshape(n_samples, n_timesteps, n_features)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.features, self.target, 
            test_size=test_size, 
            random_state=42, 
            shuffle=False  # Keep time series order
        )
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self, input_shape):
        """Build the ANN model"""
        model = Sequential([
            # Flatten the input for dense layers
            Dense(128, input_shape=(input_shape[1] * input_shape[2],), activation='relu'),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            
            Dense(1, activation='linear')  # Output layer for regression
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_model(self, X_train, X_test, y_train, y_test, epochs=100, batch_size=32):
        """Train the ANN model"""
        # Reshape data for dense layers
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        # Build model
        self.model = self.build_model(X_train.shape)
        
        # Early stopping to prevent overfitting
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        # Train the model
        history = self.model.fit(
            X_train_flat, y_train,
            validation_data=(X_test_flat, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        predictions = self.model.predict(X_test_flat)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        
        print(f"\nModel Performance for {self.symbol}:")
        print(f"Mean Squared Error: {mse:.4f}")
        print(f"Mean Absolute Error: {mae:.4f}")
        print(f"R² Score: {r2:.4f}")
        
        return predictions
    
    def plot_results(self, y_test, predictions):
        """Plot actual vs predicted prices"""
        plt.figure(figsize=(12, 6))
        plt.plot(y_test, label=f'Actual {self.symbol} Price', alpha=0.7)
        plt.plot(predictions, label=f'Predicted {self.symbol} Price', alpha=0.7)
        plt.title(f'{self.symbol} Stock Price Prediction')
        plt.xlabel('Time')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def predict_future(self, days=30):
        """Predict future stock prices"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Use the last sequence from training data
        last_sequence = self.features[-1:].reshape(1, -1)
        
        predictions = []
        for _ in range(days):
            pred = self.model.predict(last_sequence, verbose=0)
            predictions.append(pred[0][0])
            
            # Update sequence with prediction (simplified approach)
            # In practice, you'd need to update all features, not just the price
            
        return predictions

def predict_multiple_stocks(symbols, period='2y'):
    """
    Predict stock prices for multiple companies
    
    Parameters:
    symbols (list): List of stock symbols
    period (str): Time period for data
    """
    results = {}
    
    for symbol in symbols:
        print(f"\n{'='*50}")
        print(f"Processing {symbol}")
        print(f"{'='*50}")
        
        try:
            # Create predictor instance
            predictor = StockPredictor(symbol, period)
            
            # Fetch data
            predictor.fetch_data()
            
            # Create features
            predictor.create_features()
            
            # Prepare data
            X_train, X_test, y_train, y_test = predictor.prepare_data()
            
            # Train model
            history = predictor.train_model(X_train, X_test, y_train, y_test, epochs=50)
            
            # Evaluate model
            predictions = predictor.evaluate_model(X_test, y_test)
            
            # Plot results
            predictor.plot_results(y_test, predictions)
            
            # Store results
            results[symbol] = {
                'predictor': predictor,
                'predictions': predictions,
                'actual': y_test
            }
            
        except Exception as e:
            print(f"Error processing {symbol}: {str(e)}")
            continue
    
    return results

# Example usage
if __name__ == "__main__":
    # List of stock symbols to predict
    stock_symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']
    
    # Predict stocks
    results = predict_multiple_stocks(stock_symbols, period='2y')
    
    # Display summary
    print(f"\n{'='*60}")
    print("PREDICTION SUMMARY")
    print(f"{'='*60}")
    
    for symbol, result in results.items():
        if 'predictions' in result:
            actual = result['actual']
            predicted = result['predictions'].flatten()
            accuracy = 100 - (np.mean(np.abs((actual - predicted) / actual)) * 100)
            print(f"{symbol}: {accuracy:.2f}% accuracy")