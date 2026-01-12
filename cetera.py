import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# =========================
# USER INPUT
# =========================
START_MONTH = 1   # e.g. January = 1
START_YEAR = 2023 # change as needed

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
# DATE RANGE
# =========================
start_date = datetime(START_YEAR, START_MONTH, 1)
end_date = datetime.today()

# =========================
# DOWNLOAD DATA
# =========================
data = yf.download(
    list(tickers.keys()),
    start=start_date,
    end=end_date,
    group_by="ticker",
    auto_adjust=True,
    progress=False
)

# =========================
# PLOT
# =========================
plt.figure(figsize=(14, 8))

for ticker, name in tickers.items():
    try:
        plt.plot(
            data[ticker].index,
            data[ticker]["Close"],
            label=name,
            linewidth=1.5
        )
    except Exception:
        print(f"⚠️ No data available for {ticker}")

plt.title(
    f"Stock Price Performance ({start_date.strftime('%b %Y')} – Present)",
    fontsize=14
)
plt.xlabel("Date")
plt.ylabel("Adjusted Close Price (USD)")
plt.legend(fontsize=8, ncol=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
