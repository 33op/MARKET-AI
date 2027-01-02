"""Read-only, educational historical audit. Never sends a signal or order."""
import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

import backtest as bt
from instruments import INSTRUMENTS

VERSION = "17.5"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
FEATURES = ["RSI", "MACD", "MACD_SIGNAL", "SMA20", "SMA50",
            "MOMENTUM_5", "MOMENTUM_20", "VOLUME_RATIO", "DAILY_CHANGE",
            "VOLATILITY", "CONFIRMED_DAYS"]
REASONS = ("invalid_date", "duplicate_date", "nonfinite", "nonpositive",
           "ohlc_near_boundary", "ohlc_inconsistent")


def clean_history(raw):
    """Count each rejected row once, in explicit precedence order."""
    counts = dict.fromkeys(REASONS, 0)
    counts.update(raw=0 if raw is None else len(raw), accepted=0, zero_volume=0)
    empty = pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([]))
    if raw is None or raw.empty:
        return empty, counts, "empty"
    data = raw.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if not data.columns.is_unique or not set(COLUMNS).issubset(data.columns):
        return empty, counts, "invalid_schema"
    data = data[COLUMNS].copy()

    def reject(mask, reason):
        nonlocal data
        counts[reason] += int(mask.sum())
        data = data.loc[~mask].copy()

    dates = pd.to_datetime(data.index, errors="coerce")
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    data.index = dates.normalize()
    reject(data.index.isna(), "invalid_date")
    reject(data.index.duplicated(keep="last"), "duplicate_date")
    data = data.sort_index().apply(pd.to_numeric, errors="coerce")
    reject(~data.apply(lambda col: col.map(math.isfinite)).all(axis=1), "nonfinite")
    reject((data[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
           | (data["Volume"] < 0), "nonpositive")
    violation = pd.concat([
        data["Low"] - data[["Open", "Close"]].min(axis=1),
        data[["Open", "Close"]].max(axis=1) - data["High"],
        data["Low"] - data["High"],
    ], axis=1).max(axis=1)
    tolerance = data[["Open", "High", "Low", "Close"]].max(axis=1) * 1e-8
    reject((violation > 0) & (violation <= tolerance), "ohlc_near_boundary")
    reject(violation.loc[data.index] > 0, "ohlc_inconsistent")
    counts["accepted"] = len(data)
    counts["zero_volume"] = int((data["Volume"] == 0).sum())
    assert counts["raw"] == counts["accepted"] + sum(counts[k] for k in REASONS)
    return data, counts, "ok"


def download_audit(symbols):
    market, quality = {}, {}
    for symbol in dict.fromkeys(symbols):
        try:
            raw = yf.download(symbol, period=bt.HISTORY_PERIOD, interval="1d",
                              auto_adjust=True, progress=False, threads=False)
            data, counts, status = clean_history(raw)
        except Exception as exc:
            quality[symbol] = {"status": "error", "error_type": type(exc).__name__}
            continue
        if status == "ok" and len(data) < bt.MIN_SESSIONS:
            status = "short_history"
        quality[symbol] = {"status": status, **counts}
        if status == "ok":
            market[symbol] = data
    return market, quality


def descriptive_groups(market, dates):
    """Groups fixed indicator values at close t, paired with close t+1.
    Both dates must be consecutive in the common calendar and inside the fold.
    """
    groups = defaultdict(list)
    dates = list(dates)
    for data in market.values():
        for day, following in zip(dates, dates[1:]):
            if day not in data.index or following not in data.index:
                continue
            row = data.loc[day]
            if not all(math.isfinite(float(row[k])) for k in FEATURES):
                continue
            value = float((data.at[following, "Close"] / row["Close"] - 1) * 100)
            if not math.isfinite(value):
                continue
            rsi = row["RSI"]
            macd_delta = row["MACD"] - row["MACD_SIGNAL"]
            sma_delta = row["SMA20"] - row["SMA50"]
            keys = [
                "all",
                "RSI:" + ("<30" if rsi < 30 else ">70" if rsi > 70 else "30-70"),
                "MACD:" + ("above" if macd_delta > 0 else "below" if macd_delta < 0 else "equal"),
                "SMA20/SMA50:" + ("above" if sma_delta > 0 else "below" if sma_delta < 0 else "equal"),
                "score:" + str(bt.calculate_signal(row)["score"]),
            ]
            for key in keys:
                groups[key].append(value)
    return {key: {"n": len(values), "mean_pct": float(pd.Series(values).mean()),
                  "median_pct": float(pd.Series(values).median())}
            for key, values in sorted(groups.items())}


def historical_windows(market):
    calendar = bt.build_market_calendar(market)
    if len(calendar) < bt.MIN_CALENDAR_SESSIONS:
        return []
    split = len(calendar) * 7 // 10
    dates_oos = calendar[split:]
    if len(dates_oos) < 3 * max(bt.HOLDING_PERIODS):
        return []
    windows = []
    for i in range(3):
        dates = dates_oos[len(dates_oos)*i//3:len(dates_oos)*(i+1)//3]
        start, end = dates[0], dates[-1]
        print(f"AUDIT {i+1}/3: {start.date()} - {end.date()}", flush=True)
        eligible = {}
        for symbol, data in market.items():
            prices = data.loc[data.index <= end, COLUMNS]
            past = prices.loc[(prices.index < start) &
                              (prices.index >= start - pd.DateOffset(years=2))]
            if len(past) >= bt.MIN_SESSIONS:
                eligible[symbol] = bt.calculate_indicators(prices)
        window = {"start": str(start.date()), "end": str(end.date()),
                  "sessions": len(dates), "eligible": len(eligible),
                  "missing_rows": sum(len(dates) - d.index.isin(dates).sum()
                                      for d in eligible.values()),
                  "benchmark_pct": None, "historical_results": {},
                  "descriptive_groups": {}}
        window["missing_rows"] = int(window["missing_rows"])
        windows.append(window)
        if len(eligible) < 10:
            window["status"] = "insufficient_instruments"
            continue
        window["status"] = "ok"
        window["benchmark_pct"] = bt.benchmark_return(eligible, start, end, fixed_sessions=dates)
        window["descriptive_groups"] = descriptive_groups(eligible, dates)
        for horizon in bt.HOLDING_PERIODS:
            result = bt.run_portfolio_simulation(
                eligible, calendar[:split + len(dates_oos)*(i+1)//3],
                start, end, horizon, include_trade_details=True)
            if abs(result["reconciliation_error"]) > 0.01 or any(
                not start <= tr["entry_date"] <= tr["exit_date"] <= end
                for tr in result["trade_details"]
            ):
                raise ValueError("Invalid simulated ledger or window boundary")
            window["historical_results"][str(horizon)] = {
                "return_pct": result["return"], "trades": result["trades"],
                "reconciliation_error": result["reconciliation_error"]}
            print(f"  {horizon} sessions: {result['trades']} historical transactions", flush=True)
    return windows


def build_report(market, quality):
    totals = Counter()
    for item in quality.values():
        totals.update({k: item.get(k, 0) for k in (*REASONS, "raw", "accepted", "zero_volume")})
    windows = historical_windows(market)
    return {
        "version": VERSION, "baseline": bt.VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "requested": len(quality), "eligible_histories": len(market),
        "status_counts": dict(Counter(item["status"] for item in quality.values())),
        "row_counts": dict(totals), "data_quality": quality,
        "calendar_sessions": len(bt.build_market_calendar(market)),
        "windows": windows,
        "limitations": [
            "Current instrument universe and revised adjusted data; not point-in-time.",
            "Historical, previously examined OOS periods; no independent prospective validation.",
            "Fixed rules, not model training; overlapping and correlated observations.",
            "EW_UNIVERSE is an internal comparison, not WIG or WIG20.",
            "Daily data and gaps cannot reveal intraday event order.",
            "Grouping is descriptive, not a forecast or investment recommendation.",
            "Invalid-schema/download errors are separate from row-level rejection counts.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="audit-v17.5.json")
    args = parser.parse_args()
    market, quality = download_audit(INSTRUMENTS)
    report = build_report(market, quality)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                            allow_nan=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("version", "requested", "eligible_histories",
                                              "status_counts", "row_counts", "calendar_sessions")},
                     indent=2), flush=True)
    if len(report["windows"]) != 3 or any(w["status"] != "ok" for w in report["windows"]):
        raise SystemExit("Insufficient data for complete historical audit; see artifact.")


if __name__ == "__main__":
    main()
