import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np

# =========================
# USER INPUT (RUNTIME)
# =========================
while True:
    try:
        START_MONTH = int(input("Enter start MONTH (1–12): "))
        START_YEAR = int(input("Enter start YEAR (e.g. 2023): "))
        start_date = datetime(START_YEAR, START_MONTH, 1)
        break
    except ValueError:
        print("❌ Invalid input. Please enter numeric values.")

end_date = datetime.today()

# =========================
# COMPANY TICKERS
# =========================
tickers = {
    "RKLB": "Rocket Lab",
    "ASTS": "AST SpaceMobile",
    "IREN": "IREN Limited",
    "SOFI": "SoFi",
    "IONQ": "IonQ",
    "HIMS": "Hims & Hers",
    "OKLO": "Oklo",
    "QS": "QuantumScape",
    "EOSE": "Eos Energy",
    "ONDS": "Ondas Holdings",
    "PATH": "UiPath",
    "JOBY": "Joby Aviation",
    "SOUN": "SoundHound AI",
    "GLXY": "Galaxy Digital",
    "NBIS": "Nebius Group",
    "CIFR": "Cipher Mining",
    "RIVN": "Rivian",
    "RR": "Richelieu Hardware",
    "BMNR": "BitMine Immersion",
    "CLPT": "ClearPoint Neuro"
}

# =========================
# DOWNLOAD DATA
# =========================
data = yf.download(
    list(tickers.keys()),
    start=start_date,
    end=end_date,
    auto_adjust=True,
    progress=False,
    group_by="ticker"
)

# =========================
# CALCULATE TOTAL GROWTH
# =========================
growth = {}

for ticker in tickers:
    try:
        close = data[ticker]["Close"].dropna()
        if len(close) > 1:
            growth[ticker] = (close.iloc[-1] - close.iloc[0]) / close.iloc[0] * 100
    except Exception:
        pass

growth_df = (
    pd.DataFrame.from_dict(growth, orient="index", columns=["Growth_%"])
    .sort_values("Growth_%", ascending=False)
)

# =========================
# SPLIT INTO 5 GROUPS
# =========================
groups = np.array_split(growth_df.index.tolist(), 5)

# =========================
# PLOT EACH GROUP
# =========================
for i, group in enumerate(groups, start=1):
    plt.figure(figsize=(12, 7))

    for ticker in group:
        close = data[ticker]["Close"].dropna()
        plt.plot(
            close.index,
            close.values,
            label=f"{ticker} ({growth_df.loc[ticker, 'Growth_%']:.1f}%)",
            linewidth=1.8
        )

    plt.title(
        f"Growth Group {i} "
        f"({start_date.strftime('%b %Y')} – Present)",
        fontsize=14
    )
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close Price (USD)")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
