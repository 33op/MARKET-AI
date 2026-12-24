import pandas as pd

import backtest
from instruments import INSTRUMENTS


result = backtest.run_backtest(INSTRUMENTS)
oos = result["out_of_sample"]

trades_raw = oos["trades"]
details_raw = oos["trade_details"]

print("TYP trades:", type(trades_raw))
print("LICZBA trades:", len(trades_raw) if hasattr(trades_raw, "__len__") else trades_raw)
print("LICZBA trade_details:", len(details_raw) if hasattr(details_raw, "__len__") else details_raw)

if isinstance(trades_raw, list) and trades_raw and isinstance(trades_raw[0], dict):
    trades = trades_raw
else:
    trades = details_raw

df = pd.DataFrame(trades)
print("LICZBA WIERSZY W CSV:", len(df))
print("KOLUMNY:", list(df.columns))

df.to_csv("transakcje.csv", index=False)

print(
    df.groupby("entry_score")["net_profit"]
    .agg(["count", "mean", "sum"])
    .round(2)
)
