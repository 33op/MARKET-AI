import pandas as pd
import backtest

# Eksport transakcji z backtestu do CSV, z podziałem na punktację.
trades = backtest.run_backtest(backtest.INSTRUMENTS)
df = pd.DataFrame(trades)
df.to_csv("transakcje.csv", index=False)

print(df.groupby("entry_score")["net_profit"].agg(["count", "mean", "sum"]))
