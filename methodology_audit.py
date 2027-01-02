"""Educational audit of the historical report: coverage, causality and reconciliation.

No signal, selection, sizing, execution or real-time reporting is changed.
"""
import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

import backtest as bt
import historical_audit as previous
from instruments import INSTRUMENTS

VERSION = "17.6"
FAMILIES = {
    "RSI": ["RSI"],
    "MACD": ["MACD", "MACD_SIGNAL"],
    "SMA": ["SMA20", "SMA50"],
    "complete_case": previous.FEATURES,
}


def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def fingerprint(market):
    """Hash canonical cleaned inputs, independent of symbol insertion order."""
    digest = hashlib.sha256()
    for symbol, data in sorted(market.items()):
        digest.update((json.dumps(symbol, ensure_ascii=True) + "\n").encode())
        for day, row in data.sort_index()[previous.COLUMNS].iterrows():
            line = ",".join([day.date().isoformat()] + [float(v).hex() for v in row])
            digest.update((line + "\n").encode("ascii"))
    return digest.hexdigest()


def pair_coverage(market, dates):
    dates = list(dates)
    counts = Counter(expected=len(market) * max(0, len(dates)-1))
    feature_missing = Counter(dict.fromkeys(previous.FEATURES, 0))
    family_available = Counter(dict.fromkeys(FAMILIES, 0))
    for data in market.values():
        for day, following in zip(dates, dates[1:]):
            if day not in data.index:
                counts["missing_first"] += 1
                continue
            if following not in data.index:
                counts["missing_following"] += 1
                continue
            row = data.loc[day]
            if not (finite(row["Close"]) and row["Close"] > 0
                    and finite(data.at[following, "Close"])):
                counts["invalid_label"] += 1
                continue
            if not finite((data.at[following, "Close"] / row["Close"]-1)*100):
                counts["invalid_label"] += 1
                continue
            counts["valid_labels"] += 1
            if row["Volume"] == 0 or data.at[following, "Volume"] == 0:
                counts["pairs_with_zero_volume"] += 1
            missing = {c for c in previous.FEATURES if not finite(row[c])}
            feature_missing.update(missing)
            for family, cols in FAMILIES.items():
                family_available[family] += not bool(missing.intersection(cols))
    for key in ("missing_first", "missing_following", "invalid_label", "valid_labels",
                "pairs_with_zero_volume"):
        counts.setdefault(key, 0)
    if counts["expected"] != sum(counts[k] for k in (
            "missing_first", "missing_following", "invalid_label", "valid_labels")):
        raise ValueError("Pair population does not reconcile")
    return {"counts": dict(counts), "feature_missing": dict(feature_missing),
            "family_available": dict(family_available)}


def verify_groups(groups, complete_cases):
    """The same complete-case sample must partition exactly once per family."""
    checks = {"all": groups.get("all", {}).get("n", 0)}
    for family in ("RSI", "MACD", "SMA20/SMA50", "score"):
        checks[family] = sum(v["n"] for k, v in groups.items()
                             if k.startswith(family + ":"))
    if any(v != complete_cases for v in checks.values()):
        raise ValueError("Indicator group counts do not reconcile")
    if any(k.startswith("score:") and k[6:] not in {str(n) for n in range(11)}
           for k in groups):
        raise ValueError("Score outside defined range")
    return checks


def benchmark_coverage(market, dates):
    """Independent daily loop, counting the effective sample for each session."""
    dates = list(dates)
    coverage, means = [], []
    for i, day in enumerate(dates):
        values = []
        for data in market.values():
            if day not in data.index:
                continue
            if i == 0:
                base = data.at[day, "Open"]
            elif dates[i-1] in data.index:
                base = data.at[dates[i-1], "Close"]
            else:
                continue
            close = data.at[day, "Close"]
            if finite(base) and base > 0 and finite(close) and close > 0:
                value = close / base - 1
                if finite(value):
                    values.append(float(value))
        coverage.append({"date": day.date().isoformat(), "n": len(values)})
        if len(values) >= 10:
            means.append(math.fsum(values)/len(values))
    insufficient = sum(x["n"] < 10 for x in coverage)
    return {
        "min_daily_n": min((x["n"] for x in coverage), default=0),
        "max_daily_n": max((x["n"] for x in coverage), default=0),
        "insufficient_days": insufficient,
        "sessions": coverage,
        "comparison_pct": (math.prod(1+x for x in means)-1)*100
        if dates and not insufficient else None,
    }


def prefix_checks(data, cutoffs, full):
    """Compare every defined indicator on truncated and full data."""
    checks = 0
    for cutoff in cutoffs:
        prefix = data.loc[data.index <= cutoff]
        if prefix.empty:
            continue
        partial = bt.calculate_indicators(prefix)
        pd.testing.assert_frame_equal(
            partial[previous.FEATURES], full.loc[partial.index, previous.FEATURES],
            check_exact=False, rtol=1e-10, atol=1e-12)
        checks += 1
    return checks


def audit_report(market, quality, prior):
    calendar = bt.build_market_calendar(market)
    windows = []
    issues = []
    prior_windows = prior["windows"]
    if len(prior_windows) != 3:
        issues.append("Expected three historical windows")
    if not calendar:
        issues.append("No cleaned observations")
    split = len(calendar)*7//10
    expected_oos = calendar[split:]
    covered = []
    full = {k: bt.calculate_indicators(v) for k, v in market.items()}
    for fold in prior_windows:
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
        dates = [d for d in calendar if start <= d <= end]
        if not dates or len(dates) != fold["sessions"]:
            issues.append("Window calendar mismatch")
            continue
        covered.extend(dates)
        eligible = {}
        cutoff_checks = 0
        for symbol, data in market.items():
            prices = data.loc[data.index < start]
            history = prices.loc[prices.index >= start-pd.DateOffset(years=2)]
            if len(history) < bt.MIN_SESSIONS:
                continue
            cutoff_checks += prefix_checks(data, [start-pd.Timedelta(days=1), end], full[symbol])
            eligible[symbol] = full[symbol].loc[full[symbol].index <= end]
        if len(eligible) != fold["eligible"]:
            issues.append("Universe count mismatch")
        pairs = pair_coverage(eligible, dates)
        groups = verify_groups(fold["descriptive_groups"], pairs["family_available"]["complete_case"]) if fold["status"] == "ok" else {}
        benchmark = benchmark_coverage(eligible, dates)
        result = benchmark["comparison_pct"]
        reference = fold["benchmark_pct"]
        if result is None or reference is None:
            issues.append("Incomplete benchmark in " + fold["start"])
        elif not math.isclose(result, reference, abs_tol=1e-8, rel_tol=1e-10):
            issues.append("Benchmark discrepancy in " + fold["start"])
        if fold["status"] != "ok":
            issues.append("Prior fold incomplete in " + fold["start"])
        windows.append({
            "start": fold["start"], "end": fold["end"], "eligible": len(eligible),
            "prefix_checks": cutoff_checks, "pair_coverage": pairs,
            "group_partition_counts": groups, "benchmark_coverage": benchmark,
            "previous_benchmark_pct": reference,
        })
    if covered != expected_oos:
        issues.append("Historical windows do not cover OOS exactly once")
    totals = prior["row_counts"]
    rejected = sum(totals.get(r, 0) for r in previous.REASONS)
    unaccounted = totals.get("raw", 0)-totals.get("accepted", 0)-rejected
    schema_rows = sum(q.get("raw", 0) for q in quality.values() if q["status"] == "invalid_schema")
    if unaccounted != schema_rows:
        issues.append("Raw row counts do not reconcile")
    return {
        "version": VERSION, "prior_audit_version": prior["version"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"cleaned_sha256": fingerprint(market), "python": platform.python_version(),
                   "pandas": pd.__version__, "yfinance": getattr(yf, "__version__", "unknown"),
                   "symbols": len(market), "sessions": len(calendar)},
        "raw_accounting": {"row_counts": totals, "schema_rows": schema_rows,
                           "unaccounted_rows": unaccounted-schema_rows},
        "windows": windows, "issues": issues, "status": "incomplete" if issues else "ok",
        "limitations": [
            "The historical OOS sample has already been examined; this is not prospective validation.",
            "Prefix tests cover indicator calculations, not data-provider revisions or universe survivorship.",
            "Rows and dates share exposures; counts are not independent statistical trials.",
            "Coverage is based on the observed calendar, not an official exchange calendar.",
            "EW_UNIVERSE is an internal historical comparison, not an official index.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="audit-v17.6.json")
    parser.add_argument("--prior-output", default="audit-v17.5-replay.json")
    args = parser.parse_args()
    market, quality = previous.download_audit(INSTRUMENTS)
    prior = previous.build_report(market, quality)
    Path(args.prior_output).write_text(json.dumps(prior, indent=2, allow_nan=False), encoding="utf-8")
    report = audit_report(market, quality, prior)
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "issues": report["issues"], "source": report["source"],
                      "windows": [{k: w[k] for k in ("start", "end", "eligible", "prefix_checks", "pair_coverage")}
                                  for w in report["windows"]]}, indent=2), flush=True)
    if report["status"] != "ok":
        raise SystemExit("Methodology audit incomplete; inspect the JSON artifact")


if __name__ == "__main__":
    main()
