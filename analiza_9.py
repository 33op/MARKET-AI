import pandas as pd

import backtest
from instruments import INSTRUMENTS


result = backtest.run_backtest(INSTRUMENTS)

print("TYP WYNIKU:", type(result))

if isinstance(result, dict):
    print("KLUCZE WYNIKU:", list(result.keys()))
    trades = result.get("trades")
elif isinstance(result, list):
    trades = result
else:
    trades = None

if not trades:
    print("Nie znaleziono listy transakcji w wyniku backtestu.")
else:
    df = pd.DataFrame(trades)
    print("KOLUMNY:", list(df.columns))
    df.to_csv("transakcje.csv", index=False)

    if "entry_score" in df.columns and "net_profit" in df.columns:
        print(df.groupby("entry_score")["net_profit"].agg(["count", "mean", "sum"]))
    else:
        print("Brakuje kolumn entry_score lub net_profit - sprawdź KOLUMNY powyżej.")
