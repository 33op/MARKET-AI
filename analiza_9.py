import pandas as pd

import backtest
from instruments import INSTRUMENTS


def find_trades(obj):
    """Szuka listy słowników, w których są transakcje (klucz entry_score)."""
    if isinstance(obj, list):
        if obj and isinstance(obj[0], dict) and "entry_score" in obj[0]:
            return obj
        for item in obj:
            found = find_trades(item)
            if found:
                return found
    elif isinstance(obj, dict):
        for value in obj.values():
            found = find_trades(value)
            if found:
                return found
    return None


result = backtest.run_backtest(INSTRUMENTS)

print("KLUCZE WYNIKU:", list(result.keys()))
print("KLUCZE out_of_sample:", list(result["out_of_sample"].keys()))

trades = find_trades(result)

if not trades:
    print("Nie znaleziono transakcji w wyniku backtestu.")
else:
    df = pd.DataFrame(trades)
    print("KOLUMNY:", list(df.columns))
    df.to_csv("transakcje.csv", index=False)

    profit_col = next(
        (c for c in ("net_profit", "net", "profit", "pnl") if c in df.columns),
        None
    )

    if profit_col is None:
        print("Brak kolumny z zyskiem - sprawdź KOLUMNY powyżej.")
    else:
        print(f"Kolumna zysku: {profit_col}")
        print(
            df.groupby("entry_score")[profit_col]
            .agg(["count", "mean", "sum"])
            .round(2)
        )
