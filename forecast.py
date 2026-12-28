"""Next-day demand from calendar flags and completed rental counts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from dataset import load


def features(raw):
    df = raw.set_index(pd.to_datetime(raw.dteday)).sort_index()
    if not df.index.equals(pd.date_range(df.index.min(), df.index.max())):
        raise ValueError("Need exactly one observation per day")
    if df[["cnt", "holiday", "workingday"]].isna().any().any():
        raise ValueError("Incomplete daily observation")
    # Only the target date and calendar flags are known before opening.
    phase = 2 * np.pi * df.index.dayofyear / 365.25
    x = pd.DataFrame(dict(weekday=df.index.weekday, holiday=df.holiday,
                          work=df.workingday, sin=np.sin(phase), cos=np.cos(phase)))
    for lag in [1, 2, 7, 14, 21, 28]:
        x[f"lag{lag}"] = df.cnt.shift(lag)
    history = df.cnt.shift()
    x["level"] = history.rolling(7).mean()
    x["volatility"] = history.rolling(14).std()
    x["same_weekday"] = x[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    return x.assign(actual=df.cnt).dropna()


def rolling_radius(errors, window=90, coverage=.9):
    # Only completed forecasts may contribute to today's uncertainty band.
    return errors.shift().rolling(window).quantile(coverage, interpolation="higher")


@threadpool_limits.wrap(limits=1)
def backtest(raw):
    frame = features(raw)
    results = []
    for month, future in frame.loc["2011-10":].groupby(lambda day: day.to_period("M")):
        past = frame.loc[frame.index < month.start_time]
        # Learn the change relative to the recent level to accommodate growth.
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.06,
                                             max_leaf_nodes=9, l2_regularization=5,
                                             early_stopping=False, random_state=4)
        model.fit(past.drop(columns="actual"), past.actual - past.level)
        pred = future.level + model.predict(future.drop(columns="actual"))
        results.append(future[["actual", "lag7", "level", "work"]].assign(
            prediction=pred.clip(lower=0), trained_through=past.index.max()))
    out = pd.concat(results)
    radius = rolling_radius((out.actual - out.prediction).abs())
    out["low"] = (out.prediction - radius).clip(lower=0)
    out["high"] = out.prediction + radius
    return out.loc["2012"].copy()


def report(out):
    def score(d):
        errors = d[["lag7", "level", "prediction"]].sub(d.actual, axis=0).abs()
        covered = d.actual.between(d.low, d.high)
        return dict(days=len(d), mae=errors.mean().round(1).to_dict(),
                    coverage=round(float(covered.mean()), 4),
                    mean_width=round(float((d.high - d.low).mean()), 1))
    worst = (out.actual - out.prediction).abs().nlargest(5)
    return {"overall": score(out), "workdays": score(out[out.work == 1]),
            "other_days": score(out[out.work == 0]),
            "worst_days": {str(day.date()): round(value) for day, value in worst.items()}}


if __name__ == "__main__":
    results = backtest(load())
    Path("out").mkdir(exist_ok=True)
    results.to_csv("out/daily.csv", index_label="date", float_format="%.2f")
    print(json.dumps(report(results), indent=2))
