
import yfinance as yf
import pandas as pd

TICKERS = ["WIG20.WA", "^WIG20", "^WIG"]

for ticker in TICKERS:
    print(f"\n--- {ticker} ---")

    try:
        data = yf.download(
            ticker,
            period="5y",
            interval="1d",
            auto_adjust=False,
            progress=False
        )

        if data.empty:
            print("BRAK DANYCH")
            continue

        close = data["Close"]

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        close = close.dropna()

        print("Status: OK")
        print("Liczba notowań:", len(close))
        print("Pierwsza data:", close.index.min())
        print("Ostatnia data:", close.index.max())
        print("Ostatnia wartość:", float(close.iloc[-1]))

    except Exception as error:
        print("BŁĄD:", error)
