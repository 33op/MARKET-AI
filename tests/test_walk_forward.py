"""Deterministyczne dane. Żaden test nie wymaga pobrania notowań."""
import contextlib
import io
import unittest
from unittest.mock import patch

import pandas as pd

from backtest import calculate_indicators, walk_forward, run_backtest
from main import format_backtest_results, format_walk_forward, split_text_chunks


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-01-02", periods=151)
        self.market = {str(i): pd.DataFrame(
            {"Open": 100., "Close": 100., "Low": 99., "High": 101., "Volume": 500.},
            index=self.days,
        ) for i in range(10)}

    def folds(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return walk_forward(self.market, list(self.days), 105, 10)

    def test_expanding_history_and_exact_oos_coverage(self):
        windows = self.folds()
        self.assertEqual(len(windows), 3)
        seen = []
        for f in windows:
            self.assertEqual(self.days[104+len(seen)], f["history_end"])
            seen.extend(self.days[(self.days >= f["start"]) & (self.days <= f["end"])])
            self.assertEqual(f["benchmark"], 0)
            self.assertEqual(f["portfolio"], 0)
        self.assertEqual(seen, list(self.days[105:]))

    def test_future_shock_does_not_change_previous_folds(self):
        before = self.folds()
        for df in self.market.values():
            df.loc[self.days[-1], ["High", "Close"]] = 130
        after = self.folds()
        self.assertEqual(before[:2], after[:2])
        self.assertAlmostEqual(after[2]["benchmark"], 30)

    def test_eligibility_uses_history_before_first_open(self):
        self.market["9"] = self.market["9"].iloc[6:]
        first, second, _ = self.folds()
        self.assertEqual(first["eligible"], 9)
        self.assertIsNone(first["portfolio"])
        self.assertEqual(second["eligible"], 10)

    def test_missing_session_and_invalid_candle_are_reported(self):
        self.market["1"].loc[self.days[106], "High"] = 80
        self.market["2"] = self.market["2"].drop(self.days[111])
        first = self.folds()[0]
        self.assertEqual(first["invalid"], 1)
        self.assertEqual(first["missing"], 2)
        self.assertIsNone(first["benchmark"])
        self.assertIn("brak danych", " ".join(format_walk_forward([first])))

    def test_indicators_are_unchanged_when_future_rows_are_removed(self):
        df = self.market["0"]
        df["Close"] += [i % 3 - 1 for i in range(len(df))]
        pd.testing.assert_frame_equal(
            calculate_indicators(df).iloc[:121], calculate_indicators(df.iloc[:121])
        )

    def test_report_and_real_simulator(self):
        import math
        for frame in self.market.values():
            close = pd.Series(
                [100 + 0.1*i + math.sin(1.6*i) for i in range(len(frame))], index=self.days
            )
            frame["Open"] = frame["Close"] = close
            frame["High"], frame["Low"] = close + 1, close - 1
        with patch("backtest.download_history", side_effect=self.market.get), \
                contextlib.redirect_stdout(io.StringIO()):
            result = run_backtest(list(self.market))
        windows = result["walk_forward"]
        self.assertGreater(sum(f["trades"] for f in windows), 0)
        for f in windows:
            self.assertEqual(sum(s["trades"] for s in f["scores"].values()), f["trades"])
        chunks = split_text_chunks(format_backtest_results(result))
        self.assertIn("WALK-FORWARD", chunks[0])
        self.assertIn("PORÓWNANIE Z EW_UNIVERSE", chunks[-1])
        self.assertTrue(all(len(c) <= 3800 for c in chunks))
