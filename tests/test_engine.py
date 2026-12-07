from datetime import date

import pandas as pd

from ashare_quant.backtest.checker import audit_fills
from ashare_quant.backtest.engine import run_backtest
from ashare_quant.config import BacktestConfig, FeeConfig
from ashare_quant.models import round_money
from ashare_quant.portfolio import limit_turnover
from tests.helpers import bar, frame_from_bars, symbols


def _run(bars, names, calendar, instructions, **config):
    cfg = BacktestConfig(
        initial_cash=config.pop("initial_cash", 10_000),
        top_n=1,
        gross_exposure=1,
        max_weight=1,
        max_one_way_turnover=1,
        rebalance_every=1,
        participation_rate=config.pop("participation_rate", 1),
        fees=config.pop("fees", FeeConfig()),
        **config,
    )
    result = run_backtest(
        frame_from_bars(bars),
        names,
        calendar,
        cfg,
        instructions=pd.DataFrame(instructions),
    )
    violations = audit_fills(
        result["fills"],
        frame_from_bars(bars),
        names,
        participation_rate=cfg.participation_rate,
        fees=cfg.fees,
        fill_price=cfg.fill_price,
    )
    assert violations == []
    return result


def test_signal_fills_on_next_session_and_respects_t1():
    days = [date(2023, 4, 3), date(2023, 4, 4), date(2023, 4, 6)]
    quotes = [bar(date=day, open=10, high=10, low=10, close=10, limit_up=11, limit_down=9) for day in days]
    names = symbols({"symbol": "000001.SZ"})
    result = _run(
        quotes,
        names,
        days,
        [
            {"date": days[0], "symbol": "000001.SZ", "weight": 0.1},
            {"date": days[1], "symbol": "000001.SZ", "weight": 0.0},
        ],
    )
    fills = result["fills"]
    assert list(fills["date"]) == [days[1], days[2]]
    assert list(fills["side"]) == ["buy", "sell"]
    buy = fills.iloc[0]
    assert buy["quantity"] == 100
    assert buy["commission"] == 5.0
    assert buy["stamp_tax"] == 0.0
    assert buy["transfer_fee"] == 0.01
    assert result["nav"].loc[result["nav"]["date"] == days[1], "cash"].iloc[0] == round_money(10_000 - 1000 - 5.01)
    sell = fills.iloc[1]
    assert sell["stamp_tax"] == 0.5
    assert sell["commission"] == 5.0


def test_turnover_limit_scales_a_full_invest():
    scaled = limit_turnover({}, {"AAA": 1.0}, 0.2)
    assert scaled["AAA"] == 0.2
    switched = limit_turnover({"AAA": 1.0}, {"BBB": 1.0}, 0.4)
    assert abs(switched["AAA"] - 0.6) < 1e-12
    assert abs(switched["BBB"] - 0.4) < 1e-12


def test_dividend_does_not_change_wealth_and_split_changes_shares():
    days = [date(2023, 5, 8), date(2023, 5, 9), date(2023, 5, 10)]
    quotes = [
        bar(date=days[0], open=10, high=10, low=10, close=10, limit_up=11, limit_down=9, adj_factor=1),
        bar(date=days[1], open=10, high=10, low=10, close=10, limit_up=11, limit_down=9, adj_factor=1),
        bar(date=days[2], open=9, high=9.2, low=8.9, close=9, limit_up=9.9, limit_down=8.1, adj_factor=10 / 9),
    ]
    names = symbols({"symbol": "000001.SZ"})
    result = _run(
        quotes,
        names,
        days,
        [{"date": days[0], "symbol": "000001.SZ", "weight": 0.1}],
        initial_cash=10_000,
    )
    nav = result["nav"].set_index("date")["nav"]
    assert nav.loc[days[2]] == nav.loc[days[1]]

    split_days = [date(2023, 6, 1), date(2023, 6, 2), date(2023, 6, 5)]
    split_quotes = [
        bar(date=split_days[0], symbol="600005.SH", open=20, high=20, low=20, close=20, limit_up=22, limit_down=18),
        bar(date=split_days[1], symbol="600005.SH", open=20, high=20, low=20, close=20, limit_up=22, limit_down=18),
        bar(
            date=split_days[2],
            symbol="600005.SH",
            open=10,
            high=10.2,
            low=9.9,
            close=10,
            limit_up=11,
            limit_down=9,
            adj_factor=2,
            split_ratio=2,
            volume=2_000_000,
        ),
    ]
    split_names = symbols({"symbol": "600005.SH", "exchange": "SH", "lot_size": 100})
    split = _run(
        split_quotes,
        split_names,
        split_days,
        [
            {"date": split_days[0], "symbol": "600005.SH", "weight": 0.2},
            {"date": split_days[1], "symbol": "600005.SH", "weight": 0.0},
        ],
        initial_cash=10_000,
    )
    held = split["holdings"]
    before = held[held["date"] == split_days[1]]["shares"].iloc[0]
    assert before == 100
    assert held[held["date"] == split_days[2]].empty
    sold = split["fills"]
    sold = sold[sold["side"] == "sell"].iloc[0]
    assert sold["quantity"] == 200
    assert sold["date"] == split_days[2]


def test_friday_signal_trades_on_monday():
    friday = date(2023, 4, 7)
    monday = date(2023, 4, 10)
    quotes = [
        bar(date=friday, open=10, high=10, low=10, close=10),
        bar(date=monday, open=10.2, high=10.4, low=10.1, close=10.3),
    ]
    result = _run(
        quotes,
        symbols({"symbol": "000001.SZ"}),
        [friday, monday],
        [{"date": friday, "symbol": "000001.SZ", "weight": 0.2}],
        initial_cash=20_000,
    )
    assert list(result["fills"]["date"]) == [monday]
    assert result["fills"].iloc[0]["price"] == 10.2


def test_duplicate_calendar_date_cannot_sell_shares_bought_that_day():
    first = date(2023, 4, 3)
    second = date(2023, 4, 4)
    quotes = [
        bar(date=first, open=10, high=10.2, low=9.8, close=10.1, limit_up=11, limit_down=9),
        bar(date=second, open=10, high=10.2, low=9.8, close=10.1, limit_up=11, limit_down=9),
    ]
    result = _run(
        quotes,
        symbols({"symbol": "000001.SZ"}),
        [first, second, second],
        [
            {"date": first, "symbol": "000001.SZ", "weight": 1.0},
            {"date": second, "symbol": "000001.SZ", "weight": 0.0},
        ],
        initial_cash=100_000,
    )
    fills = result["fills"]
    assert list(fills["date"]) == [second]
    assert list(fills["side"]) == ["buy"]
    assert list(result["nav"]["date"]) == [first, second]


def test_checker_flags_illegal_same_day_sell():
    quote = bar()
    bad = pd.DataFrame(
        [
            {
                "date": quote.date,
                "symbol": quote.symbol,
                "side": "buy",
                "quantity": 100,
                "price": 10,
                "commission": 5,
                "stamp_tax": 0,
                "transfer_fee": 0.01,
            },
            {
                "date": quote.date,
                "symbol": quote.symbol,
                "side": "sell",
                "quantity": 100,
                "price": 10,
                "commission": 5,
                "stamp_tax": 0.5,
                "transfer_fee": 0.01,
            },
        ]
    )
    violations = audit_fills(
        bad,
        frame_from_bars([quote]),
        symbols({"symbol": "000001.SZ"}),
        participation_rate=1,
        fees=FeeConfig(),
        fill_price="next_open",
    )
    assert any("T+1" in item for item in violations)
