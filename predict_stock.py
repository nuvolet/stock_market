import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import datetime

# Load data
df = pd.read_csv('portfolio_data.csv', parse_dates=['date'])

# Sort data
df = df.sort_values(['portfolio', 'date'])

# Feature Engineering
df['dayofweek'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['day'] = df['date'].dt.day

# Lag feature (previous day value)
df['value_lag1'] = df.groupby('portfolio')['value'].shift(1)

# Target: Predict next-day market value
df['target'] = df.groupby('portfolio')['value'].shift(-1)

# Drop rows with missing lag/target
df.dropna(inplace=True)

# Encode portfolio names
le = LabelEncoder()
df['portfolio_encoded'] = le.fit_transform(df['portfolio'])

# Define features and target
features = ['portfolio_encoded', 'value_lag1', 'dayofweek', 'month', 'year', 'day']
X = df[features]
y = df['target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

# Train model
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse:.2f}")

# Plot results
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label='Actual', alpha=0.7)
plt.plot(y_pred, label='Predicted', alpha=0.7)
plt.title('Stock Market Prediction (Portfolio Value)')
plt.xlabel('Time Step')
plt.ylabel('Market Value')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
