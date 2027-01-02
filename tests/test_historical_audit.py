import json
import math
import unittest
from unittest.mock import patch

import pandas as pd
import historical_audit as audit
import backtest as bt


def history(n=180):
    idx = pd.bdate_range("2024-01-01", periods=n)
    close = pd.Series([100 + i * .1 + math.sin(1.6*i) for i in range(n)], index=idx)
    return pd.DataFrame({"Open": close-.1, "High": close+1, "Low": close-1,
                         "Close": close, "Volume": [1000 + (i % 3)*100 for i in range(n)]},
                        index=idx)


class HistoricalAuditTests(unittest.TestCase):
    def test_quality_reasons_and_conservation(self):
        data = history(9)
        data.iloc[1, data.columns.get_loc("Close")] = float("inf")
        data.iloc[2, data.columns.get_loc("Volume")] = -1
        data.iloc[3, data.columns.get_loc("High")] = data.iloc[3]["Close"] - 1e-9
        data.iloc[4, data.columns.get_loc("Low")] = data.iloc[4]["Close"] + 1
        data.iloc[5, data.columns.get_loc("Volume")] = 0
        data.iloc[6, data.columns.get_loc("Close")] = float("nan")
        data.index = [*data.index[:8], pd.NaT]
        data = pd.concat([data, data.iloc[[0]]])
        clean, counts, status = audit.clean_history(data)
        self.assertEqual(status, "ok")
        self.assertEqual(counts["raw"], 10)
        self.assertEqual(counts["accepted"], 3)
        self.assertEqual(counts["invalid_date"], 1)
        self.assertEqual(counts["duplicate_date"], 1)
        self.assertEqual(counts["nonfinite"], 2)
        self.assertEqual(counts["nonpositive"], 1)
        self.assertEqual(counts["ohlc_near_boundary"], 1)
        self.assertEqual(counts["ohlc_inconsistent"], 1)
        self.assertEqual(counts["zero_volume"], 1)
        self.assertTrue(clean.index.is_unique)

    def test_invalid_schema_and_empty(self):
        self.assertEqual(audit.clean_history(None)[2], "empty")
        self.assertEqual(audit.clean_history(history().drop(columns="Close"))[2], "invalid_schema")

    def test_normalize_multiindex_and_timezone(self):
        raw = history(3)
        raw.index = raw.index.tz_localize("Europe/Warsaw")
        raw.columns = pd.MultiIndex.from_product([raw.columns, ["TEST"]])
        data, counts, status = audit.clean_history(raw)
        self.assertEqual(status, "ok")
        self.assertEqual(counts["accepted"], 3)
        self.assertEqual(data.index[0], pd.Timestamp("2024-01-01"))

    def test_source_error_and_short_history(self):
        with patch.object(audit.yf, "download", side_effect=[history(3), RuntimeError()], create=True):
            market, quality = audit.download_audit(["A", "B", "A"])
        self.assertFalse(market)
        self.assertEqual(quality["A"]["status"], "short_history")
        self.assertEqual(quality["B"]["status"], "error")

    def test_groups_exclude_outside_window_and_gaps(self):
        data = bt.calculate_indicators(history())
        dates = list(data.index[-5:-1])
        groups = audit.descriptive_groups({"A": data}, dates)
        self.assertEqual(groups["all"]["n"], 3)
        data = data.drop(dates[1])
        groups = audit.descriptive_groups({"A": data}, dates)
        self.assertEqual(groups["all"]["n"], 1)

    def test_three_windows_all_horizons_and_json(self):
        market = {str(i): history() for i in range(10)}
        windows = audit.historical_windows(market)
        self.assertEqual(len(windows), 3)
        self.assertEqual(sum(w["sessions"] for w in windows), 54)
        for w in windows:
            self.assertEqual(w["status"], "ok")
            self.assertEqual(w["eligible"], 10)
            self.assertEqual(set(w["historical_results"]), {"3", "5", "7", "10", "15"})
            self.assertIsNotNone(w["benchmark_pct"])
            for result in w["historical_results"].values():
                self.assertLessEqual(abs(result["reconciliation_error"]), .01)
        self.assertGreater(sum(r["trades"] for w in windows for r in w["historical_results"].values()), 0)
        self.assertLess(windows[0]["end"], windows[1]["start"])
        json.dumps(windows, allow_nan=False)

    def test_no_data(self):
        report = audit.build_report({}, {})
        self.assertEqual(report["windows"], [])
        self.assertEqual(report["calendar_sessions"], 0)
