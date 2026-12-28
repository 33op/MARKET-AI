
import yfinance as yf
import pandas as pd

print("YFINANCE VERSION:", yf.__version__)

for ticker in ["WIG20.WA", "WIG.WA"]:
    print(f"\n{'=' * 40}")
    print("TEST:", ticker)

    try:
        stock = yf.Ticker(ticker)

        for period in ["5y", "max"]:
            print(f"\n--- Ticker.history period={period} ---")

            data = stock.history(
                period=period,
                interval="1d",
                auto_adjust=False
            )

            print("Liczba rekordów:", len(data))
            print("Kolumny:", list(data.columns))

            if not data.empty:
                print("Pierwsze daty:")
                print(data.head(3))
                print("Ostatnie daty:")
                print(data.tail(3))

        print("\n--- DOWNLOAD ---")

        data = yf.download(
            ticker,
            start="2021-01-01",
            end="2026-12-29",
            interval="1d",
            auto_adjust=False,
            progress=False
        )

        print("Liczba rekordów:", len(data))

    except Exception as e:
        print("ERROR:", repr(e))
