from datetime import date, timedelta

import pandas as pd

from ashare_quant.config import BacktestConfig
from ashare_quant.factors import compute_factors, information_date, price_volume_factors
from ashare_quant.portfolio import composite_scores
from ashare_quant.sample_data import HOLIDAYS, trading_days
from ashare_quant.universe import pit_symbols
from tests.helpers import bar, frame_from_bars, symbols


def test_pit_constituents_do_not_use_future_members():
    table = pd.DataFrame(
        [
            {"index_code": "000300.SH", "symbol": "000001.SZ", "in_date": "2020-01-01", "out_date": "2023-05-08"},
            {"index_code": "000300.SH", "symbol": "600004.SH", "in_date": "2023-05-08", "out_date": ""},
            {"index_code": "000905.SH", "symbol": "600004.SH", "in_date": "2020-01-01", "out_date": ""},
        ]
    )
    before = pit_symbols(table, "000300.SH", date(2023, 5, 5))
    on_change = pit_symbols(table, "000300.SH", date(2023, 5, 8))
    assert before == {"000001.SZ"}
    assert "600004.SH" in on_change
    assert "000001.SZ" not in on_change


def test_price_factor_ignores_future_bars():
    days = [date(2023, 1, 2) + timedelta(days=i) for i in range(40)]
    # 只用工作日，避免测试依赖交易所假期
    days = [day for day in days if day.weekday() < 5][:30]
    quotes = []
    price = 10.0
    for index, day in enumerate(days):
        price = round(price * (1.001 if index % 2 == 0 else 0.999), 2)
        quotes.append(bar(date=day, open=price, high=price, low=price, close=price, limit_up=None, limit_down=None))
    original = frame_from_bars(quotes)
    base = price_volume_factors(original)
    changed = original.copy()
    last = changed["date"].max()
    changed.loc[changed["date"] == last, "close"] = changed.loc[changed["date"] == last, "close"] * 3
    changed.loc[changed["date"] == last, "adj_factor"] = 4
    mutated = price_volume_factors(changed)
    probe = days[24]
    left = base.loc[base["date"] == probe, "momentum_20"].iloc[0]
    right = mutated.loc[mutated["date"] == probe, "momentum_20"].iloc[0]
    assert left == right


def test_fundamental_uses_announce_date_or_conservative_lag():
    calendar = [date(2023, 3, 6) + timedelta(days=i) for i in range(10) if (date(2023, 3, 6) + timedelta(days=i)).weekday() < 5]
    announced = information_date(date(2023, 3, 6), date(2023, 3, 10), calendar, lag_sessions=2)
    lagged = information_date(date(2023, 3, 6), None, calendar, lag_sessions=2)
    assert announced == date(2023, 3, 10)
    assert lagged == date(2023, 3, 8)
    assert information_date(date(2023, 3, 6), date(2023, 3, 7), calendar, lag_sessions=2) == date(2023, 3, 7)

    quotes = [bar(date=day, close=10, open=10, high=10, low=10) for day in calendar]
    fundamentals = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "report_period": "2023-03-06", "announce_date": "2023-03-10", "bps": 8},
            {"symbol": "000001.SZ", "report_period": "2023-03-06", "announce_date": "2023-03-08", "bps": 9},
        ]
    )
    # 后一条公告更早，不能被更晚的公告提前使用；3 月 8 日只能看到 bps 9 还是两条都可用？
    # 3 月 8 日公告的记录 available=3/8，3 月 10 日的 available=3/10。
    factors = compute_factors(frame_from_bars(quotes), fundamentals, calendar, lag_sessions=2)
    early = factors.loc[factors["date"] == date(2023, 3, 7), "book_to_price"].iloc[0]
    mid = factors.loc[factors["date"] == date(2023, 3, 8), "book_to_price"].iloc[0]
    late = factors.loc[factors["date"] == date(2023, 3, 10), "book_to_price"].iloc[0]
    assert pd.isna(early)
    assert mid == 9 / 10
    assert late == 8 / 10


def test_missing_announce_waits_until_after_statutory_deadline():
    calendar = trading_days(date(2022, 12, 1), date(2023, 5, 31), HOLIDAYS)
    duplicated = calendar[:30] + calendar
    released = information_date(date(2022, 12, 31), None, calendar, 60)
    assert released == date(2023, 5, 4)
    assert information_date(date(2022, 12, 31), None, duplicated, 60) == released
    assert information_date(date(2022, 12, 31), None, calendar, 2) == date(2023, 5, 4)
    assert information_date(date(2022, 12, 31), date(2023, 3, 20), calendar, 60) == date(2023, 3, 20)
    short = [day for day in calendar if day <= date(2023, 3, 31)]
    assert information_date(date(2022, 12, 31), None, short, 2) is None
    assert information_date(date(2023, 3, 31), None, calendar, 2) == date(2023, 5, 4)
    half = trading_days(date(2023, 6, 30), date(2023, 9, 5))
    assert information_date(date(2023, 6, 30), None, half, 2) == date(2023, 9, 1)
    third = trading_days(date(2023, 9, 30), date(2023, 11, 3))
    assert information_date(date(2023, 9, 30), None, third, 2) == date(2023, 11, 1)


def test_no_scores_when_no_factor_has_cross_sectional_information():
    day = date(2023, 3, 1)
    quotes = [
        bar(date=day, symbol="000001.SZ", open=10, high=10, low=10, close=10),
        bar(date=day, symbol="000002.SZ", open=10, high=10, low=10, close=10),
    ]
    factors = pd.DataFrame(
        [
            {"date": day, "symbol": "000001.SZ", "momentum_20": pd.NA, "book_to_price": pd.NA},
            {"date": day, "symbol": "000002.SZ", "momentum_20": pd.NA, "book_to_price": pd.NA},
        ]
    )
    names = symbols({"symbol": "000001.SZ"}, {"symbol": "000002.SZ"})
    constituents = pd.DataFrame(
        [
            {"index_code": "000300.SH", "symbol": "000001.SZ", "in_date": "2020-01-01", "out_date": ""},
            {"index_code": "000300.SH", "symbol": "000002.SZ", "in_date": "2020-01-01", "out_date": ""},
        ]
    )
    config = BacktestConfig(factor_weights={"momentum_20": 1.0, "book_to_price": 0.1})
    scores = composite_scores(factors, frame_from_bars(quotes), names, constituents, config)
    assert scores.empty


def test_scores_drop_suspended_names():
    day = date(2023, 4, 10)
    quotes = [
        bar(date=day, symbol="000001.SZ", close=10, open=10, high=10, low=10),
        bar(date=day, symbol="000002.SZ", close=10, open=10, high=10, low=10, is_suspended=True, volume=0),
    ]
    # 因子窗口不足时分数来自 book，这里直接构造因子表
    factors = pd.DataFrame(
        [
            {"date": day, "symbol": "000001.SZ", "momentum_20": 0.2, "book_to_price": 0.4},
            {"date": day, "symbol": "000002.SZ", "momentum_20": 0.9, "book_to_price": 0.1},
        ]
    )
    names = symbols({"symbol": "000001.SZ"}, {"symbol": "000002.SZ"})
    constituents = pd.DataFrame(
        [
            {"index_code": "000300.SH", "symbol": "000001.SZ", "in_date": "2020-01-01", "out_date": ""},
            {"index_code": "000300.SH", "symbol": "000002.SZ", "in_date": "2020-01-01", "out_date": ""},
        ]
    )
    config = BacktestConfig(factor_weights={"momentum_20": 1.0})
    scores = composite_scores(factors, frame_from_bars(quotes), names, constituents, config)
    assert set(scores["symbol"]) == {"000001.SZ"}
