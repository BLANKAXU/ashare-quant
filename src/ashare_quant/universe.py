"""时点成分与上市状态。out_date 为失效日，当天起不再属于指数。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.models import as_date, listed_on, symbol_meta


def normalize_constituents(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["index_code", "symbol", "in_date"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"成分表缺少列: {missing}")
    out = frame.copy()
    if "out_date" not in out.columns:
        out["out_date"] = None
    out["index_code"] = out["index_code"].astype(str)
    out["symbol"] = out["symbol"].astype(str)
    out["in_date"] = out["in_date"].map(as_date)
    out["out_date"] = out["out_date"].map(as_date)
    out = out.dropna(subset=["in_date"])
    return out.reset_index(drop=True)


def pit_symbols(constituents: pd.DataFrame, index_code: str, day: date) -> set[str]:
    """历史日期只用当时已经纳入、且尚未调出的成分，不用样本期末成分回填。"""
    frame = normalize_constituents(constituents)
    matched = frame[frame["index_code"] == index_code]
    names: set[str] = set()
    for record in matched.to_dict("records"):
        out_date = record["out_date"]
        if record["in_date"] <= day and (out_date is None or day < out_date):
            names.add(record["symbol"])
    return names


def active_symbols(symbols: pd.DataFrame, day: date, candidates: set[str] | None = None) -> set[str]:
    meta = symbol_meta(symbols)
    names = set(meta) if candidates is None else set(candidates)
    return {symbol for symbol in names if symbol in meta and listed_on(meta[symbol], day)}
