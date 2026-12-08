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


_BJ_EXCHANGES = {"BJ", "BSE", "XBEI"}


def is_beijing_symbol(symbol: str, exchange: str | None = None) -> bool:
    """北交所：代码以 .BJ 结尾，或 exchange 为 BJ / BSE / 北京。

    裸代码（没有交易所后缀）沿用 ``to_exchange_symbol`` 的前缀：4、8、92 开头。
    已经写成 .SH / .SZ 的代码不再按前缀改判，除非 exchange 字段本身是北交所。
    """
    if _exchange_is_beijing(exchange):
        return True
    text = str(symbol).strip().upper()
    if text.endswith(".BJ"):
        return True
    if text.endswith((".SH", ".SZ")):
        return False
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return False
    digits = digits.zfill(6)
    if len(digits) > 6:
        digits = digits[-6:]
    return digits.startswith(("8", "4", "92"))


def exclude_beijing(symbols) -> list[str]:
    """按代码后缀去掉北交所，保持原来的顺序。"""
    return [str(symbol) for symbol in symbols if not is_beijing_symbol(str(symbol))]


def beijing_mask(symbols: pd.Series, exchanges: pd.Series | None = None) -> pd.Series:
    """与 ``symbols`` 对齐的布尔序列。True 表示该行是北交所。"""
    symbol_list = symbols.tolist()
    if exchanges is None:
        flags = [is_beijing_symbol(str(symbol)) for symbol in symbol_list]
    else:
        flags = [
            is_beijing_symbol(str(symbol), None if _missing_label(exchange) else str(exchange))
            for symbol, exchange in zip(symbol_list, exchanges.tolist())
        ]
    return pd.Series(flags, index=symbols.index)


def _exchange_is_beijing(exchange: str | None) -> bool:
    if _missing_label(exchange):
        return False
    label = str(exchange).strip()
    if "北京" in label:
        return True
    return label.upper() in _BJ_EXCHANGES


def _missing_label(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}
