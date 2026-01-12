import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# USER SETTINGS
# =========================
TICKERS = [
    "AIQ", "BOTZ", "QTUM", "KOMP",
    "NVDA", "MSFT", "GOOGL", "IBM",
    "PLTR", "SNOW",
    "IONQ", "RGTI", "QBTS"
]

START_DATE = "2023-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")
INITIAL_INVESTMENT = 10000  # USD
EQUAL_WEIGHT = True        # Change to False if using custom weights

# =========================
# DOWNLOAD DATA
# =========================
data = yf.download(TICKERS, start=START_DATE, end=END_DATE)["Adj Close"]

# Drop assets with missing data
data = data.dropna(axis=1)

# =========================
# RETURNS
# =========================
daily_returns = data.pct_change().dropna()

# Weights
if EQUAL_WEIGHT:
    weights = pd.Series(1 / len(data.columns), index=data.columns)
else:
    # Custom weights example
    weights = pd.Series({
        "AIQ": 0.15, "BOTZ": 0.15, "QTUM": 0.10, "KOMP": 0.10,
        "NVDA": 0.15, "MSFT": 0.10, "GOOGL": 0.05, "IBM": 0.05,
        "PLTR": 0.05, "SNOW": 0.05,
        "IONQ": 0.03, "RGTI": 0.01, "QBTS": 0.01
    })

# =========================
# PORTFOLIO PERFORMANCE
# =========================
portfolio_returns = daily_returns.dot(weights)
portfolio_value = (1 + portfolio_returns).cumprod() * INITIAL_INVESTMENT

# Individual asset growth
asset_growth = (1 + daily_returns).cumprod() * (INITIAL_INVESTMENT / len(weights))

# =========================
# SUMMARY STATS
# =========================
total_return = (portfolio_value.iloc[-1] / INITIAL_INVESTMENT - 1) * 100
annualized_return = portfolio_returns.mean() * 252 * 100
volatility = portfolio_returns.std() * (252 ** 0.5) * 100

print("\n📊 PORTFOLIO SUMMARY")
print(f"Initial Investment: ${INITIAL_INVESTMENT:,.2f}")
print(f"Final Value: ${portfolio_value.iloc[-1]:,.2f}")
print(f"Total Return: {total_return:.2f}%")
print(f"Annualized Return: {annualized_return:.2f}%")
print(f"Volatility: {volatility:.2f}%")

# =========================
# PLOTS
# =========================
plt.figure(figsize=(12, 6))
plt.plot(portfolio_value, label="AI & Quantum Portfolio")
plt.title("AI & Quantum Portfolio Growth")
plt.xlabel("Date")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
for ticker in asset_growth.columns:
    plt.plot(asset_growth[ticker], label=ticker, alpha=0.6)

plt.title("Individual Asset Growth")
plt.xlabel("Date")
plt.ylabel("Value ($)")
plt.legend(ncol=3)
plt.grid(True)
plt.show()
