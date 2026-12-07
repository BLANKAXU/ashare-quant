"""测试里用的最小行情。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.models import Bar


def bar(**kwargs) -> Bar:
    values = {
        "date": date(2023, 4, 3),
        "symbol": "000001.SZ",
        "open": 10.0,
        "high": 10.2,
        "low": 9.8,
        "close": 10.1,
        "volume": 1_000_000,
        "amount": 10_000_000,
        "adj_factor": 1.0,
        "limit_up": 11.0,
        "limit_down": 9.0,
        "is_suspended": False,
        "split_ratio": 1.0,
    }
    values.update(kwargs)
    return Bar(**values)


def frame_from_bars(items: list[Bar]) -> pd.DataFrame:
    return pd.DataFrame([item.__dict__ for item in items])


def symbols(*rows: dict) -> pd.DataFrame:
    base = {
        "name": "测试",
        "asset_type": "stock",
        "exchange": "SZ",
        "list_date": "2020-01-01",
        "delist_date": "",
        "lot_size": 100,
        "limit_pct": 0.1,
        "is_st": 0,
    }
    records = []
    for row in rows:
        merged = dict(base)
        merged.update(row)
        records.append(merged)
    return pd.DataFrame(records)
