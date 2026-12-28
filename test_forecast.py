import unittest
import pandas as pd
from dataset import load
from forecast import features, backtest, rolling_radius


class ForecastTests(unittest.TestCase):
    def test_future_counts_do_not_leak(self):
        data = load()
        before = features(data).drop(columns="actual")
        data.loc[data.dteday >= "2012-02-01", "cnt"] = 0
        after = features(data).drop(columns="actual")
        pd.testing.assert_frame_equal(before.loc[:"2012-02-01"], after.loc[:"2012-02-01"])
        self.assertNotEqual(before.loc["2012-02-02", "lag1"], after.loc["2012-02-02", "lag1"])

    def test_weather_and_subtotals_unused(self):
        data = load()
        pd.testing.assert_frame_equal(features(data), features(data[["dteday","holiday","workingday","cnt"]]))

    def test_calendar_gap(self):
        with self.assertRaises(ValueError):
            features(load().drop(index=50))

    def test_current_error_excluded(self):
        self.assertEqual(rolling_radius(pd.Series([1, 2, 3, 100]), 3).iloc[-1], 3)

    def test_full_year(self):
        rows = backtest(load())
        self.assertEqual(len(rows), 366)
        self.assertTrue((rows.trained_through < rows.index).all())
        self.assertTrue((rows.low <= rows.high).all())
