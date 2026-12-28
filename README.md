# Should we replace the seven-day average?

A next-day forecast for total bike rentals. I would keep the trailing average as the default on this benchmark. Boosting beats last week's count but misses the stronger baseline by about 50 rentals a day.

## Backtest results

Mean absolute error in rentals per day. Lower is better.

| Forecast | All 366 days | 250 workdays | 116 other days |
|---|---:|---:|---:|
| Same weekday last week | 1,110.4 | 989.3 | 1,371.4 |
| Trailing seven-day mean | **847.8** | **759.2** | 1,038.9 |
| Gradient boosting | 898.2 | 836.3 | **1,031.6** |

The gain on non-workdays is only 7.3 rentals per day. Switching models by day type after examining the results risks overfitting this year.

## Reproduce

Use Python 3.12 in a new virtual environment.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python forecast.py
~~~

Inspect [results.json](results.json) or open the generated out/daily.csv. Each row contains the last model training date, baselines, actual count, forecast and interval. Start with 29 October 2012, the largest miss. Check the counts either side of it before deciding whether a model should have anticipated the drop.

## Forecast contract

- At the end of day D, predict D+1. Refit on the first of every month with all earlier days, updating lag features daily. This evaluates successive one-day forecasts.
- Predict the change relative to the recent mean. Include only completed demand, weekday, holiday and seasonal features. Same-day observed weather is unavailable, and casual plus registered rentals would reveal the target.
- Use October through December 2011 to start collecting errors. Report January through December 2012. A test changes future counts and verifies that earlier features stay identical.
- Set the interval radius from the 90th percentile of the previous 90 absolute forecast errors. Observed coverage is 89.34% overall and 83.62% on non-workdays. These are empirical bands without an independence guarantee. Average width is 3,609 rentals, large enough to limit operational value.

A useful next comparison would add archived weather forecasts with issue timestamps. Historical observed weather would overstate what a real forecast could use.

## Data

Hadi Fanaee-T, [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first run downloads the historical day.csv from a fixed [Udacity mirror revision](https://github.com/udacity/deep-learning-v2-pytorch/blob/83d69f31047c0daa0d24c500eb3ba850c3380f89/project-bikesharing/Bike-Sharing-Dataset/day.csv). The loader checks the file digest. No demand forecasting claims are made for current cities.
