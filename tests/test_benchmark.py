"""Testy EW_UNIVERSE na sztucznych notowaniach, bez połączenia z giełdą."""
import io
import unittest
from contextlib import redirect_stdout

import pandas as pd

from backtest import benchmark_return


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2025-01-02", periods=104)
        self.start, self.middle, self.end = self.days[-3:]
        self.market = {
            str(i): pd.DataFrame({"Open": 100.0, "Close": 100.0}, index=self.days)
            for i in range(10)
        }

    def measure(self, start=None, end=None):
        self.log = io.StringIO()
        with redirect_stdout(self.log):
            return benchmark_return(
                self.market,
                self.start if start is None else start,
                self.end if end is None else end,
            )

    def test_includes_first_session_and_counts_it_once(self):
        for frame in self.market.values():
            frame.loc[self.start:, "Close"] = 110
        self.assertAlmostEqual(self.measure(), 10)
        self.assertIn("3 sesji", self.log.getvalue())

    def test_single_session(self):
        for frame in self.market.values():
            frame.loc[self.start, "Close"] = 90
        self.assertAlmostEqual(self.measure(end=self.start), -10)

    def test_excludes_overnight_gap_before_start(self):
        for frame in self.market.values():
            frame.loc[self.start:, ["Open", "Close"]] = 120
        self.assertAlmostEqual(self.measure(), 0)

    def test_compounds_daily_means_not_individual_final_returns(self):
        # Dzień 1: średnia +10%, dzień 2: +5%, dzień 3: 0%.
        for i in range(5):
            self.market[str(i)].loc[self.start:, "Close"] = 120
        for i in range(5, 10):
            self.market[str(i)].loc[self.middle:, "Close"] = 110
        self.assertAlmostEqual(self.measure(), 15.5)

    def test_each_stock_uses_its_own_open(self):
        for i, frame in enumerate(self.market.values()):
            opening = 20 if i < 5 else 200
            frame.loc[self.start, "Open"] = opening
            frame.loc[self.start:, "Close"] = opening * (1.2 if i < 5 else 0.9)
        self.assertAlmostEqual(self.measure(), 5)

    def test_no_valid_open_is_not_a_zero_return(self):
        for frame in self.market.values():
            frame.loc[self.start, "Open"] = 0
        self.assertIsNone(self.measure())

    def test_missing_endpoint_never_uses_an_earlier_close(self):
        for day in (self.start, self.end):
            with self.subTest(day=day):
                for frame in self.market.values():
                    frame.loc[day, "Close"] = float("nan")
                self.assertIsNone(self.measure())
                for frame in self.market.values():
                    frame.loc[day, "Close"] = 100

    def test_future_quotes_cannot_qualify_a_short_series(self):
        # Dziesiąta spółka ma 99 notowań na dzień końca testu.
        self.market["9"] = self.market["9"].iloc[2:].copy()
        self.assertIsNone(self.measure(start=self.days[98], end=self.days[100]))

    def test_too_few_stocks(self):
        self.market.pop("9")
        self.assertIsNone(self.measure())

    def test_reversed_dates(self):
        self.assertIsNone(self.measure(start=self.end, end=self.start))
