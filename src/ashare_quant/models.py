"""日期、价格与行情条的基础类型。金额按人民币分四舍五入。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import pandas as pd


def as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "nat", "null"}:
        return None
    compact = text[:8]
    if len(compact) == 8 and compact.isdigit():
        return datetime.strptime(compact, "%Y%m%d").date()
    return datetime.strptime(text[:10].replace("/", "-"), "%Y-%m-%d").date()


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def as_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return default
    return float(value)


def decimal_of(value: float | int | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def round_money(value: float | Decimal) -> float:
    quantized = decimal_of(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(quantized)


def round_tick(value: float) -> float:
    quantized = decimal_of(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(quantized)


def limit_price(prev_close: float, pct: float) -> float:
    """按交易所习惯，把涨跌停价四舍五入到 0.01 元。pct 为 +0.10 或 -0.10。"""
    raw = decimal_of(prev_close) * (Decimal(1) + decimal_of(pct))
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def price_ticks(value: float | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return int(decimal_of(round_tick(float(value))) * 100)


def notional(price: float, quantity: int) -> Decimal:
    return decimal_of(price) * Decimal(int(quantity))


@dataclass(frozen=True)
class Bar:
    date: date
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float
    adj_factor: float
    limit_up: float | None
    limit_down: float | None
    is_suspended: bool
    split_ratio: float


BAR_COLUMNS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adj_factor",
    "limit_up",
    "limit_down",
    "is_suspended",
    "split_ratio",
]


def normalize_bars(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in BAR_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"行情缺少列: {missing}")
    out = frame.loc[:, BAR_COLUMNS].copy()
    out["date"] = out["date"].map(as_date)
    out["symbol"] = out["symbol"].astype(str)
    for column in ("open", "high", "low", "close", "volume", "amount", "adj_factor", "split_ratio"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["limit_up"] = pd.to_numeric(out["limit_up"], errors="coerce")
    out["limit_down"] = pd.to_numeric(out["limit_down"], errors="coerce")
    out["is_suspended"] = out["is_suspended"].map(as_bool)
    out["adj_factor"] = out["adj_factor"].fillna(1.0)
    out["split_ratio"] = out["split_ratio"].fillna(1.0)
    out["amount"] = out["amount"].fillna(out["volume"] * out["close"])
    out = out.dropna(subset=["date", "symbol", "open", "close"])
    out = out.drop_duplicates(subset=["date", "symbol"], keep="last")
    out = out.sort_values(["date", "symbol"]).reset_index(drop=True)
    return out


def bars_from_frame(frame: pd.DataFrame) -> dict[tuple[date, str], Bar]:
    normalized = normalize_bars(frame)
    lookup: dict[tuple[date, str], Bar] = {}
    for record in normalized.to_dict("records"):
        limit_up = record["limit_up"]
        limit_down = record["limit_down"]
        bar = Bar(
            date=record["date"],
            symbol=record["symbol"],
            open=float(record["open"]),
            high=float(record["high"]),
            low=float(record["low"]),
            close=float(record["close"]),
            volume=float(record["volume"]),
            amount=float(record["amount"]),
            adj_factor=float(record["adj_factor"]),
            limit_up=None if pd.isna(limit_up) else float(limit_up),
            limit_down=None if pd.isna(limit_down) else float(limit_down),
            is_suspended=bool(record["is_suspended"]),
            split_ratio=float(record["split_ratio"]),
        )
        lookup[(bar.date, bar.symbol)] = bar
    return lookup


def symbol_meta(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    required = ["symbol", "asset_type", "lot_size", "list_date"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"证券主数据缺少列: {missing}")
    meta: dict[str, dict[str, Any]] = {}
    for record in frame.to_dict("records"):
        symbol = str(record["symbol"])
        meta[symbol] = {
            "symbol": symbol,
            "name": str(record.get("name") or symbol),
            "asset_type": str(record.get("asset_type") or "stock"),
            "lot_size": int(record.get("lot_size") or 100),
            "list_date": as_date(record.get("list_date")),
            "delist_date": as_date(record.get("delist_date")),
            "limit_pct": as_float(record.get("limit_pct")),
        }
    return meta


def listed_on(meta: dict[str, Any], day: date) -> bool:
    list_date = meta.get("list_date")
    delist_date = meta.get("delist_date")
    if list_date is not None and day < list_date:
        return False
    if delist_date is not None and day >= delist_date:
        return False
    return True
