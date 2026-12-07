"""合成夹具。代码只演示交易所后缀和板块规则，价格不是真实行情。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.models import limit_price, price_ticks, round_tick

HOLIDAYS = {
    date(2023, 1, 2),
    date(2023, 1, 23),
    date(2023, 1, 24),
    date(2023, 1, 25),
    date(2023, 1, 26),
    date(2023, 1, 27),
    date(2023, 4, 5),
    date(2023, 4, 29),
    date(2023, 4, 30),
    date(2023, 5, 1),
    date(2023, 5, 2),
    date(2023, 5, 3),
    date(2023, 6, 22),
    date(2023, 6, 23),
}

SPECS = [
    ("000001.SZ", "合成银行", "stock", 100, 0.10, 12.0, "2020-01-01", ""),
    ("000002.SZ", "合成红利", "stock", 100, 0.10, 15.0, "2020-01-01", ""),
    ("000003.SZ", "合成退市", "stock", 100, 0.10, 8.0, "2020-01-01", ""),
    ("000004.SZ", "合成停牌", "stock", 100, 0.10, 9.5, "2020-01-01", ""),
    ("000005.SZ", "合成涨停", "stock", 100, 0.10, 11.0, "2020-01-01", ""),
    ("000006.SZ", "合成跌停", "stock", 100, 0.10, 14.0, "2020-01-01", ""),
    ("000010.SZ", "合成后进", "stock", 100, 0.10, 18.0, "2020-01-01", ""),
    ("000011.SZ", "合成非成分", "stock", 100, 0.10, 7.5, "2020-01-01", ""),
    ("000012.SZ", "合成次新", "stock", 100, 0.10, 22.0, "", ""),
    ("300001.SZ", "合成创业板", "stock", 100, 0.20, 16.0, "2020-01-01", ""),
    ("688001.SH", "合成科创", "stock", 200, 0.20, 30.0, "2020-01-01", ""),
    ("600001.SH", "合成ST", "stock", 100, 0.05, 6.5, "2020-01-01", ""),
    ("600002.SH", "合成沪市甲", "stock", 100, 0.10, 13.0, "2020-01-01", ""),
    ("600003.SH", "合成沪市乙", "stock", 100, 0.10, 19.0, "2020-01-01", ""),
    ("600004.SH", "合成调入", "stock", 100, 0.10, 10.5, "2020-01-01", ""),
    ("600005.SH", "合成送转", "stock", 100, 0.10, 20.0, "2020-01-01", ""),
    ("510300.SH", "合成沪市ETF", "etf", 100, 0.10, 4.0, "2020-01-01", ""),
    ("159915.SZ", "合成深市ETF", "etf", 100, 0.10, 2.2, "2020-01-01", ""),
]


def trading_days(start: date, end: date, holidays: set[date] | None = None) -> list[date]:
    skipped = holidays or set()
    days = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5 and cursor not in skipped:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _pull_inside(price: float, limit_up: float, limit_down: float) -> float:
    if price_ticks(price) == price_ticks(limit_up) and limit_up - 0.01 > limit_down:
        return round_tick(limit_up - 0.01)
    if price_ticks(price) == price_ticks(limit_down) and limit_down + 0.01 < limit_up:
        return round_tick(limit_down + 0.01)
    if price > limit_up:
        return limit_up if price_ticks(limit_up) != price_ticks(price) else round_tick(limit_up - 0.01)
    if price < limit_down:
        return limit_down if price_ticks(limit_down) != price_ticks(price) else round_tick(limit_down + 0.01)
    return price


def _normal_ohlc(rng: np.random.Generator, prev: float, limit_pct: float) -> tuple[float, float, float, float, float, float]:
    limit_up = limit_price(prev, limit_pct)
    limit_down = limit_price(prev, -limit_pct)
    band = max(limit_pct * 0.55, 0.01)
    shock = float(np.clip(rng.normal(0, limit_pct / 5), -band, band))
    gap = float(np.clip(rng.normal(0, limit_pct / 8), -band, band))
    close = _pull_inside(round_tick(prev * (1 + shock)), limit_up, limit_down)
    open_ = _pull_inside(round_tick(prev * (1 + gap)), limit_up, limit_down)
    high = max(open_, close)
    low = min(open_, close)
    return open_, high, low, close, limit_up, limit_down


def build_fixture_bundle(seed: int = 42) -> dict:
    calendar = trading_days(date(2022, 12, 1), date(2023, 7, 31), HOLIDAYS)
    bar_days = [day for day in calendar if date(2023, 3, 1) <= day <= date(2023, 7, 31)]
    if len(bar_days) < 90:
        raise RuntimeError(f"夹具交易日过少: {len(bar_days)}")
    events = {
        "suspend_symbol": "000004.SZ",
        "suspend_dates": bar_days[25:28],
        "limit_up_symbol": "000005.SZ",
        "limit_up_date": bar_days[40],
        "limit_down_symbol": "000006.SZ",
        "limit_down_date": bar_days[42],
        "dividend_symbol": "000002.SZ",
        "dividend_date": bar_days[50],
        "split_symbol": "600005.SH",
        "split_date": bar_days[60],
        "delist_symbol": "000003.SZ",
        "delist_date": bar_days[75],
        "pit_add_symbol": "600004.SH",
        "pit_add_date": bar_days[45],
        "pit_remove_symbol": "000006.SZ",
        "pit_remove_date": bar_days[45],
        "late_add_symbol": "000010.SZ",
        "late_add_date": bar_days[55],
        "list_mid_symbol": "000012.SZ",
        "list_mid_date": bar_days[15],
        "leave_index_symbol": "000003.SZ",
        "leave_index_date": bar_days[68],
    }
    suspend = set(events["suspend_dates"])
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    symbol_rows = []
    for spec in SPECS:
        symbol, name, asset_type, lot, limit_pct, initial, list_date, _delist = spec
        child = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        list_on = events["list_mid_date"] if symbol == events["list_mid_symbol"] else date.fromisoformat(list_date)
        delist_on = events["delist_date"] if symbol == events["delist_symbol"] else None
        price = float(initial)
        factor = 1.0
        symbol_rows.append(
            {
                "symbol": symbol,
                "name": name,
                "asset_type": asset_type,
                "exchange": symbol.split(".")[-1],
                "list_date": list_on.isoformat(),
                "delist_date": "" if delist_on is None else delist_on.isoformat(),
                "lot_size": lot,
                "limit_pct": limit_pct,
                "is_st": 1 if "ST" in name else 0,
            }
        )
        for day in bar_days:
            if day < list_on or (delist_on is not None and day >= delist_on):
                continue
            split_ratio = 1.0
            suspended = symbol == events["suspend_symbol"] and day in suspend
            if suspended:
                open_ = high = low = close = price
                limit_up = limit_price(price, limit_pct)
                limit_down = limit_price(price, -limit_pct)
                volume = 0
                amount = 0.0
            elif symbol == events["limit_up_symbol"] and day == events["limit_up_date"]:
                limit_up = limit_price(price, limit_pct)
                limit_down = limit_price(price, -limit_pct)
                open_ = high = low = close = limit_up
                volume = 800_000
                amount = round(volume * close, 2)
                price = close
            elif symbol == events["limit_down_symbol"] and day == events["limit_down_date"]:
                limit_up = limit_price(price, limit_pct)
                limit_down = limit_price(price, -limit_pct)
                open_ = high = low = close = limit_down
                volume = 800_000
                amount = round(volume * close, 2)
                price = close
            elif symbol == events["dividend_symbol"] and day == events["dividend_date"]:
                theoretical = round_tick(price - 0.5)
                if theoretical <= 0:
                    theoretical = round_tick(price * 0.95)
                factor = price * factor / theoretical
                limit_up = limit_price(theoretical, limit_pct)
                limit_down = limit_price(theoretical, -limit_pct)
                open_ = high = low = close = theoretical
                volume = 1_000_000
                amount = round(volume * close, 2)
                price = close
            elif symbol == events["split_symbol"] and day == events["split_date"]:
                theoretical = round_tick(price / 2)
                factor = price * factor / theoretical
                split_ratio = 2.0
                limit_up = limit_price(theoretical, limit_pct)
                limit_down = limit_price(theoretical, -limit_pct)
                open_ = high = low = close = theoretical
                volume = 1_200_000
                amount = round(volume * close, 2)
                price = close
            else:
                open_, high, low, close, limit_up, limit_down = _normal_ohlc(child, price, limit_pct)
                volume = int(child.integers(800_000, 1_500_000)) // 100 * 100
                amount = round(volume * (open_ + close) / 2, 2)
                price = close
            rows.append(
                {
                    "date": day.isoformat(),
                    "symbol": symbol,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "amount": amount,
                    "adj_factor": factor,
                    "limit_up": limit_up,
                    "limit_down": limit_down,
                    "is_suspended": int(suspended),
                    "split_ratio": split_ratio,
                }
            )
    initial_members = [
        "000001.SZ",
        "000002.SZ",
        "000003.SZ",
        "000004.SZ",
        "000005.SZ",
        "000006.SZ",
        "300001.SZ",
        "600001.SH",
        "600002.SH",
        "600003.SH",
        "688001.SH",
        "600005.SH",
    ]
    constituent_rows = [
        {
            "index_code": "000300.SH",
            "symbol": symbol,
            "in_date": "2020-01-01",
            "out_date": "",
        }
        for symbol in initial_members
    ]
    for row in constituent_rows:
        if row["symbol"] == events["pit_remove_symbol"]:
            row["out_date"] = events["pit_remove_date"].isoformat()
        if row["symbol"] == events["leave_index_symbol"]:
            row["out_date"] = events["leave_index_date"].isoformat()
    constituent_rows.append(
        {
            "index_code": "000300.SH",
            "symbol": events["pit_add_symbol"],
            "in_date": events["pit_add_date"].isoformat(),
            "out_date": "",
        }
    )
    constituent_rows.append(
        {
            "index_code": "000300.SH",
            "symbol": events["late_add_symbol"],
            "in_date": events["late_add_date"].isoformat(),
            "out_date": "",
        }
    )
    fundamentals = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "report_period": "2022-12-31", "announce_date": "2023-03-20", "bps": 8.2},
            {"symbol": "000001.SZ", "report_period": "2023-03-31", "announce_date": "2023-04-25", "bps": 7.7},
            {"symbol": "000002.SZ", "report_period": "2022-12-31", "announce_date": "", "bps": 5.5},
            {"symbol": "600002.SH", "report_period": "2022-12-31", "announce_date": "2023-03-15", "bps": 11.0},
            {"symbol": "600003.SH", "report_period": "2022-12-31", "announce_date": "2023-08-01", "bps": 4.0},
        ]
    )
    return {
        "bars": pd.DataFrame(rows),
        "symbols": pd.DataFrame(symbol_rows),
        "calendar": pd.DataFrame({"trade_date": [day.isoformat() for day in calendar]}),
        "constituents": pd.DataFrame(constituent_rows),
        "fundamentals": fundamentals,
        "events": events,
        "seed": seed,
    }


def write_fixture_bundle(directory: Path, seed: int = 42) -> dict:
    bundle = build_fixture_bundle(seed)
    directory.mkdir(parents=True, exist_ok=True)
    bundle["symbols"].to_csv(directory / "symbols.csv", index=False)
    bundle["calendar"].to_csv(directory / "calendar.csv", index=False)
    bundle["constituents"].to_csv(directory / "constituents.csv", index=False)
    bundle["fundamentals"].to_csv(directory / "fundamentals.csv", index=False)
    bundle["bars"].to_csv(directory / "bars.csv", index=False)
    return bundle
