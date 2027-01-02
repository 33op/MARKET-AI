import copy
import math
import unittest

import pandas as pd
import backtest as bt
import historical_audit as previous
import methodology_audit as audit
from test_historical_audit import history


class MethodologyTests(unittest.TestCase):
    def test_hash_order_and_data_change(self):
        a, b = history(), history(181)
        self.assertEqual(audit.fingerprint({"A": a, "B": b}),
                         audit.fingerprint({"B": b, "A": a}))
        original = audit.fingerprint({"A": a})
        a.iloc[-1, a.columns.get_loc("Close")] += .01
        self.assertNotEqual(original, audit.fingerprint({"A": a}))

    def test_family_coverage_and_gap(self):
        data = bt.calculate_indicators(history())
        dates = list(data.index[-5:])
        data.loc[dates[0], "RSI"] = math.nan
        data = data.drop(dates[2])
        result = audit.pair_coverage({"A": data}, dates)
        self.assertEqual(result["counts"]["expected"], 4)
        self.assertEqual(result["counts"]["missing_first"], 1)
        self.assertEqual(result["counts"]["missing_following"], 1)
        self.assertEqual(result["counts"]["valid_labels"], 2)
        self.assertEqual(result["family_available"]["RSI"], 1)
        self.assertEqual(result["family_available"]["MACD"], 2)
        self.assertEqual(result["family_available"]["complete_case"], 1)

    def test_partition_and_invalid_score(self):
        counts = {k: {"n": 2} for k in ("all", "RSI:<30", "MACD:above",
                                          "SMA20/SMA50:above", "score:9")}
        audit.verify_groups(counts, 2)
        counts["score:9"]["n"] = 1
        with self.assertRaises(ValueError):
            audit.verify_groups(counts, 2)
        counts["score:11"] = counts.pop("score:9")
        counts["score:11"]["n"] = 2
        with self.assertRaises(ValueError):
            audit.verify_groups(counts, 2)

    def test_prefix_and_tampering(self):
        data = history()
        full = bt.calculate_indicators(data)
        cutoff = data.index[-10]
        self.assertEqual(audit.prefix_checks(data, [cutoff], full), 1)
        full.loc[cutoff, "RSI"] += 1
        with self.assertRaises(AssertionError):
            audit.prefix_checks(data, [cutoff], full)

    def test_benchmark_floor_and_gap(self):
        data = history()
        dates = list(data.index[-5:])
        market = {str(i): data.copy() for i in range(10)}
        coverage = audit.benchmark_coverage(market, dates)
        expected = bt.benchmark_return(market, dates[0], dates[-1], fixed_sessions=dates)
        self.assertAlmostEqual(coverage["comparison_pct"], expected)
        market["0"] = market["0"].drop(dates[2])
        coverage = audit.benchmark_coverage(market, dates)
        self.assertEqual(coverage["insufficient_days"], 2)
        self.assertIsNone(coverage["comparison_pct"])

    def test_integration_and_missing_benchmark(self):
        market = {str(i): history() for i in range(10)}
        quality = {k: {"status": "ok", "raw": len(v), "accepted": len(v)}
                   for k, v in market.items()}
        prior = previous.build_report(market, quality)
        report = audit.audit_report(market, quality, prior)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(sum(w["prefix_checks"] for w in report["windows"]), 60)
        broken = copy.deepcopy(prior)
        broken["windows"][0]["benchmark_pct"] = None
        self.assertEqual(audit.audit_report(market, quality, broken)["status"], "incomplete")

    def test_empty_is_not_success(self):
        self.assertEqual(audit.audit_report({}, {}, previous.build_report({}, {}))["status"], "incomplete")
