import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from matplotlib.backends.backend_pdf import PdfPages

# =========================
# USER INPUT
# =========================
START_MONTH = int(input("Enter the start month (1-12): "))
START_YEAR = int(input("Enter the start year (e.g., 2024): "))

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
    "RR.TO": "Richelieu Hardware",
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
print("Downloading stock data...")
data = yf.download(
    list(tickers.keys()),
    start=start_date,
    end=end_date,
    group_by="ticker",
    auto_adjust=True,
    progress=False
)

# =========================
# CALCULATE MAX GROWTH
# =========================
growth_dict = {}

for ticker in tickers.keys():
    try:
        ticker_data = data[ticker]
        if not ticker_data.empty:
            initial_price = ticker_data["Close"].iloc[0]
            max_price = ticker_data["Close"].max()
            growth = (max_price - initial_price) / initial_price
            growth_dict[ticker] = growth
    except Exception:
        print(f"⚠️ Warning: Could not process data for {ticker}")

# Sort tickers by growth descending
sorted_tickers = sorted(growth_dict.items(), key=lambda x: x[1], reverse=True)
sorted_tickers_list = [t[0] for t in sorted_tickers]

# =========================
# CREATE GROUPS
# =========================
groups = [sorted_tickers_list[i:i + 5] for i in range(0, 20, 5)]

# =========================
# PLOT GROUPS
# =========================
for i, group in enumerate(groups, 1):
    fig = plt.figure(figsize=(14, 8))
    
    for ticker in group:
        try:
            ticker_data = data[ticker]
            plt.plot(
                ticker_data.index,
                ticker_data["Close"],
                label=tickers[ticker],
                linewidth=1.5
            )
        except Exception:
            print(f"⚠️ Warning: Could not plot data for {ticker}")

    plt.title(f"Group {i} Stock Performance ({start_date.strftime('%b %Y')} – Present)", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close Price (USD)")
    plt.legend(fontsize=8, ncol=2, loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename_png = f"group_{i}_stock_{timestamp}.png"
    filename_pdf = f"group_{i}_stock_{timestamp}.pdf"
    
    plt.savefig(filename_png, dpi=300)
    print(f"📂 Image saved as '{filename_png}'")
    
    with PdfPages(filename_pdf) as pdf:
        pdf.savefig(fig)
        print(f"📂 PDF saved as '{filename_pdf}'")
    
    plt.close(fig)

print("✅ All groups plotted and saved successfully!")
