from datetime import date

import pandas as pd

from ashare_quant.backtest.rules import (
    compute_fees,
    corporate_action_cash,
    limit_block_reason,
    try_fill,
)
from ashare_quant.config import FeeConfig
from ashare_quant.data.providers import apply_limits
from ashare_quant.factors import backward_adjusted, forward_adjusted
from ashare_quant.models import limit_price, notional
from tests.helpers import bar

FEES = FeeConfig()


def test_t1_blocks_shares_bought_today_and_allows_older_shares():
    quote = bar()
    blocked = try_fill(
        side="sell",
        quantity=100,
        bar=quote,
        sellable=0,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
        allow_odd_lot=True,
    )
    assert blocked.filled_qty == 0
    assert blocked.reason == "T+1可卖不足"

    partial = try_fill(
        side="sell",
        quantity=150,
        bar=quote,
        sellable=100,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
        allow_odd_lot=True,
    )
    assert partial.filled_qty == 100
    assert partial.rejected_qty == 50
    assert "T+1可卖不足" in partial.reason


def test_one_word_limit_up_and_down_do_not_fill():
    up = bar(open=11, high=11, low=11, close=11, limit_up=11, limit_down=9, volume=500_000)
    buy = try_fill(
        side="buy",
        quantity=100,
        bar=up,
        sellable=0,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    assert buy.filled_qty == 0
    assert buy.reason == "一字涨停"

    down = bar(open=9, high=9, low=9, close=9, limit_up=11, limit_down=9, volume=500_000)
    sell = try_fill(
        side="sell",
        quantity=100,
        bar=down,
        sellable=100,
        cash=0,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
        allow_odd_lot=True,
    )
    assert sell.filled_qty == 0
    assert sell.reason == "一字跌停"


def test_open_at_limit_is_refused_even_if_the_board_later_breaks():
    quote = bar(open=11, high=11, low=10.4, close=10.6, limit_up=11, limit_down=9)
    assert limit_block_reason(quote, "buy", quote.open) == "涨停价无法买入"
    result = try_fill(
        side="buy",
        quantity=100,
        bar=quote,
        sellable=0,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    assert result.filled_qty == 0
    assert result.reason == "涨停价无法买入"


def test_adjustment_returns_match_and_limits_use_raw_prices():
    import pandas as pd

    raw = pd.Series([10.0, 9.0])
    factor = pd.Series([1.0, 10 / 9])
    hfq = backward_adjusted(raw, factor)
    qfq = forward_adjusted(raw, factor)
    assert (hfq.pct_change().dropna() == qfq.pct_change().dropna()).all()
    shares, cash = corporate_action_cash(100, 10, 1, 9, 10 / 9, 1)
    assert shares == 100
    assert cash == 100
    split_shares, split_cash = corporate_action_cash(100, 20, 1, 10, 2, 2)
    assert split_shares == 200
    assert split_cash == 0
    # 涨停价按未复权前收计算。后复权价格是 20，不能拿去算 10% 涨停。
    quote = bar(open=9, high=9.2, low=8.9, close=9.1, limit_up=11, limit_down=9, adj_factor=10 / 9)
    assert limit_block_reason(quote, "sell", quote.open) == "跌停价无法卖出"
    assert limit_block_reason(quote, "buy", quote.open) is None


def test_missing_limit_price_does_not_fill():
    quote = bar(limit_up=None, limit_down=None)
    buy = try_fill(
        side="buy",
        quantity=100,
        bar=quote,
        sellable=0,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    sell = try_fill(
        side="sell",
        quantity=100,
        bar=quote,
        sellable=100,
        cash=0,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
        allow_odd_lot=True,
    )
    assert buy.filled_qty == 0
    assert buy.reason == "涨跌停价缺失"
    assert sell.filled_qty == 0
    assert sell.reason == "涨跌停价缺失"


def test_ex_rights_limit_uses_unadjusted_theoretical_price():
    raw = pd.DataFrame(
        [
            {
                "date": date(2023, 5, 8),
                "symbol": "000002.SZ",
                "open": 10,
                "high": 10,
                "low": 10,
                "close": 10,
                "volume": 1_000_000,
                "amount": 10_000_000,
                "adj_factor": 1.0,
                "limit_up": None,
                "limit_down": None,
                "is_suspended": False,
                "split_ratio": 1.0,
            },
            {
                "date": date(2023, 5, 9),
                "symbol": "000002.SZ",
                "open": 10.45,
                "high": 10.45,
                "low": 10.45,
                "close": 10.45,
                "volume": 1_000_000,
                "amount": 10_450_000,
                "adj_factor": 10 / 9.5,
                "limit_up": None,
                "limit_down": None,
                "is_suspended": False,
                "split_ratio": 1.0,
            },
        ]
    )
    symbols = pd.DataFrame([{"symbol": "000002.SZ", "limit_pct": 0.10}])
    limited = apply_limits(raw, symbols)
    assert pd.isna(limited.iloc[0]["limit_up"])
    assert float(limited.iloc[1]["limit_up"]) == limit_price(9.5, 0.10)
    assert float(limited.iloc[1]["limit_down"]) == limit_price(9.5, -0.10)
    ex_bar = bar(
        date=date(2023, 5, 9),
        symbol="000002.SZ",
        open=10.45,
        high=10.45,
        low=10.45,
        close=10.45,
        limit_up=float(limited.iloc[1]["limit_up"]),
        limit_down=float(limited.iloc[1]["limit_down"]),
        adj_factor=10 / 9.5,
        volume=1_000_000,
    )
    blocked = try_fill(
        side="buy",
        quantity=100,
        bar=ex_bar,
        sellable=0,
        cash=100_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    assert blocked.filled_qty == 0
    assert blocked.reason == "一字涨停"


def test_fees_stamp_only_on_stock_sells_and_minimum_commission():
    buy_commission, buy_stamp, buy_transfer = compute_fees(notional(10, 100), "buy", "stock", FEES)
    sell_commission, sell_stamp, sell_transfer = compute_fees(notional(10, 100), "sell", "stock", FEES)
    etf_commission, etf_stamp, etf_transfer = compute_fees(notional(10, 100), "sell", "etf", FEES)
    assert (buy_commission, buy_stamp, buy_transfer) == (5.0, 0.0, 0.01)
    assert (sell_commission, sell_stamp, sell_transfer) == (5.0, 0.5, 0.01)
    assert etf_stamp == 0.0
    assert etf_commission == 5.0
    assert etf_transfer == 0.01


def test_participation_cap_and_suspension_and_delist():
    thin = bar(volume=1_000)
    buy = try_fill(
        side="buy",
        quantity=500,
        bar=thin,
        sellable=0,
        cash=1_000_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=0.1,
        fees=FEES,
    )
    assert buy.filled_qty == 100
    assert "流动性上限" in buy.reason

    halted = try_fill(
        side="buy",
        quantity=100,
        bar=bar(is_suspended=True, volume=0),
        sellable=0,
        cash=1_000_000,
        lot_size=100,
        asset_type="stock",
        listed=True,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    assert halted.reason == "停牌"

    dead = try_fill(
        side="buy",
        quantity=100,
        bar=bar(),
        sellable=0,
        cash=1_000_000,
        lot_size=100,
        asset_type="stock",
        listed=False,
        fill_price="next_open",
        participation_rate=1,
        fees=FEES,
    )
    assert dead.reason == "退市或未上市"
    assert date(2023, 4, 3).isoformat() == "2023-04-03"
