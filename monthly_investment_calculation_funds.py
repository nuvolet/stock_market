# Monthly investment calculation for $500 per month

import pandas as pd

monthly_investment = 500

returns = {
    "FDYZX": {
        "1Y": 0.189,
        "3Y": 0.282,
        "5Y": 0.101,
        "10Y": 0.169
    },
    "SBSPX": {
        "1Y": 0.144,
        "3Y": 0.199,
        "5Y": 0.147,
        "10Y": 0.14
    }
}

years_map = {
    "1Y": 1,
    "3Y": 3,
    "5Y": 5,
    "10Y": 10
}

def future_value(monthly, annual_return, years):
    monthly_rate = (1 + annual_return) ** (1/12) - 1
    months = years * 12
    fv = 0
    for _ in range(months):
        fv = fv * (1 + monthly_rate) + monthly
    return round(fv, 2)

results = []

for fund, data in returns.items():
    for period, r in data.items():
        fv = future_value(monthly_investment, r, years_map[period])
        invested = monthly_investment * years_map[period] * 12
        results.append([fund, period, invested, fv])

df = pd.DataFrame(results, columns=["Fund", "Period", "Total Invested ($)", "Ending Value ($)"])
df
