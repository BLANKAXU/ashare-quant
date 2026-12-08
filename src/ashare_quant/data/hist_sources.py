"""股票日线多源选择。

顺序固定为新浪 → 腾讯 → 东财。空表、缺列、收盘没有有效数字，
或腾讯成交量/成交额的单位对不上时，不采用这一源，改试下一个。
这样新浪失败会落到腾讯，但不会把手数或万元悄悄写成股和元。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

# 腾讯原始接口：非科创板成交量多为「手」，成交额为「万元」。
# akshare 有的版本已换成股和元，有的版本只换了一边，旧版还会把成交量标成 amount。
# 用成交额 / (成交量 × 收盘) 的中位数区分，识别不了就拒绝，不猜。
_LOT_YUAN = (50.0, 500.0)  # 手 + 元 → 成交量 ×100
_SHARE_YUAN = (0.2, 50.0)  # 股 + 元 → 不动
_LOT_WANYUAN = (0.002, 0.2)  # 手 + 万元 → 成交量 ×100，成交额 ×10000
_SHARE_WANYUAN = (0.00002, 0.002)  # 股 + 万元 → 成交额 ×10000

_FIELDS = {
    "date": ("date", "日期"),
    "open": ("open", "开盘"),
    "high": ("high", "最高"),
    "low": ("low", "最低"),
    "close": ("close", "收盘"),
    "volume": ("volume", "成交量"),
    "amount": ("amount", "成交额"),
}


def pick_column(frame: pd.DataFrame, *names: str) -> str | None:
    lookup = {str(column).lower(): column for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return name
        found = lookup.get(name.lower())
        if found is not None:
            return found
    return None


def daily_hist_usable(frame: pd.DataFrame | None) -> bool:
    """有日期、开高低收、成交量和成交额，且价格与成交额里至少有一个有限数。"""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return False
    columns: dict[str, str] = {}
    for field, names in _FIELDS.items():
        found = pick_column(frame, *names)
        if found is None:
            return False
        columns[field] = found
    for field in ("open", "high", "low", "close", "amount"):
        series = pd.to_numeric(frame[columns[field]], errors="coerce")
        values = series.to_numpy(dtype=float)
        if not np.isfinite(values).any():
            return False
    return True


def normalize_tencent_daily(frame: pd.DataFrame | None, symbol: str = "") -> pd.DataFrame:
    """把腾讯日线收成「成交量为股、成交额为元」。

    单位对不上已知的四档时抛出 ValueError，调用方应改试下一源。
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("empty")
    vol_col = pick_column(frame, "volume", "成交量")
    amt_col = pick_column(frame, "amount", "成交额")
    close_col = pick_column(frame, "close", "收盘")
    if vol_col is None or amt_col is None or close_col is None:
        raise ValueError(f"{symbol} 腾讯日线缺少成交量或成交额，拒绝采用以免把量当成成交额")
    out = frame.copy()
    close = pd.to_numeric(out[close_col], errors="coerce")
    volume = pd.to_numeric(out[vol_col], errors="coerce")
    amount = pd.to_numeric(out[amt_col], errors="coerce")
    ratio = amount / (volume.replace(0, np.nan) * close.replace(0, np.nan))
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    median = ratio.median(skipna=True)
    if median is None or not np.isfinite(median):
        raise ValueError(f"{symbol} 腾讯成交量单位无法识别")
    median = float(median)
    vol_scale, amt_scale = _tencent_scales(median)
    if vol_scale is None:
        raise ValueError(f"{symbol} 腾讯成交量单位无法识别 ratio={median:.6g}")
    out[vol_col] = volume * vol_scale
    out[amt_col] = amount * amt_scale
    out.attrs["hist_volume_scale"] = vol_scale
    out.attrs["hist_amount_scale"] = amt_scale
    return out


def _tencent_scales(median: float) -> tuple[int, int] | tuple[None, None]:
    if _LOT_YUAN[0] <= median < _LOT_YUAN[1]:
        return 100, 1
    if _SHARE_YUAN[0] <= median < _SHARE_YUAN[1]:
        return 1, 1
    if _LOT_WANYUAN[0] <= median < _LOT_WANYUAN[1]:
        return 100, 10_000
    if _SHARE_WANYUAN[0] <= median < _SHARE_WANYUAN[1]:
        return 1, 10_000
    return None, None


def fetch_daily_hist(
    attempts: list[tuple[str, Callable[[], pd.DataFrame]]],
    *,
    symbol: str = "",
    normalize_tx: bool = True,
) -> pd.DataFrame:
    """按顺序采用第一个可用日线，并在 attrs['hist_source'] 记下来源。

    ``normalize_tx`` 只该在未复权时打开。后复权收盘会被因子放大，
    不能再拿成交额 / (成交量 × 收盘) 判断手还是股。
    """
    errors: list[str] = []
    for label, call in attempts:
        try:
            frame = call()
        except Exception as exc:
            errors.append(f"{label}:{exc}")
            continue
        if label == "tx" and normalize_tx:
            try:
                frame = normalize_tencent_daily(frame, symbol)
            except ValueError as exc:
                errors.append(f"{label}:{exc}")
                continue
        if not daily_hist_usable(frame):
            errors.append(f"{label}:unusable")
            continue
        out = frame.copy()
        out.attrs["hist_source"] = label
        return out
    raise RuntimeError("股票行情失败: " + " | ".join(errors))
