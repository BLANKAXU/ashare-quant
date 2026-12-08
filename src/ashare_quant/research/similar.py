"""相似日筛选：窄幅 ±带宽，以及冲高回落。次日收益用相邻可成交 K 线的未复权收盘。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.models import as_date

PAIR_COLUMNS = ["date", "next_date", "next_ret", "close", "next_close", "day_ret"]
# 只吸收二进制小数误差，不放宽规则本身。1e-12 远小于 1 个最小价位。
_EPS = 1e-12


def with_day_return(trade: pd.DataFrame) -> pd.DataFrame:
    frame = trade.copy()
    frame["_ord"] = range(len(frame))
    frame = frame.sort_values(["date", "_ord"], kind="mergesort").drop(columns=["_ord"]).reset_index(drop=True)
    close = frame["close"].astype(float)
    frame["day_ret"] = close / close.shift(1) - 1.0
    return frame


def screen_pm05(
    trade: pd.DataFrame,
    *,
    band: float = 0.005,
    anchor_date: date | None = None,
) -> tuple[pd.DataFrame, dict]:
    """|日收益率| <= band。给出锚定日时，改为与锚定日收益率相差不超过 band，且锚定日不进样本。

    band=0.005 表示相对前收 ±0.5%。没有下一根可成交 K 线的日子不计入。
    """
    if band < 0:
        raise ValueError("band 不能为负")
    work = with_day_return(trade)
    anchor = as_date(anchor_date) if anchor_date is not None else None
    anchor_ret = None
    if anchor is not None:
        matched_anchor = work[work["date"].map(as_date) == anchor]
        if matched_anchor.empty or pd.isna(matched_anchor.iloc[0]["day_ret"]):
            raise ValueError(f"锚定日 {anchor.isoformat()} 没有日收益率（不在可成交序列里，或是第一根）")
        anchor_ret = float(matched_anchor.iloc[0]["day_ret"])
    rows: list[dict] = []
    for index in range(len(work) - 1):
        day_ret = work.iloc[index]["day_ret"]
        if pd.isna(day_ret):
            continue
        day = as_date(work.iloc[index]["date"])
        if anchor is not None and day == anchor:
            continue
        if anchor_ret is None:
            gap = abs(float(day_ret))
        else:
            gap = abs(float(day_ret) - anchor_ret)
        if gap <= band + _EPS:
            rows.append(_pair(work, index))
    meta = {
        "band": float(band),
        "anchor_date": None if anchor is None else anchor.isoformat(),
        "anchor_ret": anchor_ret,
        "anchor_excluded": anchor is not None,
    }
    return pd.DataFrame(rows, columns=PAIR_COLUMNS), meta


def screen_rally_fade(
    trade: pd.DataFrame,
    *,
    rally_min: float = 0.03,
    close_max: float = 0.01,
    fade_pos: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """冲高回落。

    - 最高 / 前收 - 1 >= rally_min（默认 3%）
    - 收盘 / 前收 - 1 <= close_max（默认不超过 +1%）
    - 最高 > 最低，且 (最高 - 收盘) / (最高 - 最低) >= fade_pos（默认收盘落在日内区间下半）
    """
    work = with_day_return(trade)
    rows: list[dict] = []
    for index in range(1, len(work) - 1):
        prev_close = float(work.iloc[index - 1]["close"])
        if not _finite(prev_close) or prev_close == 0:
            continue
        high = float(work.iloc[index]["high"])
        low = float(work.iloc[index]["low"])
        close = float(work.iloc[index]["close"])
        if high / prev_close - 1 < rally_min - _EPS:
            continue
        if close / prev_close - 1 > close_max + _EPS:
            continue
        span = high - low
        if span <= 0 or (high - close) / span < fade_pos - _EPS:
            continue
        rows.append(_pair(work, index))
    meta = {"rally_min": float(rally_min), "close_max": float(close_max), "fade_pos": float(fade_pos)}
    return pd.DataFrame(rows, columns=PAIR_COLUMNS), meta


def _pair(work: pd.DataFrame, index: int) -> dict:
    current = work.iloc[index]
    nxt = work.iloc[index + 1]
    close = float(current["close"])
    next_close = float(nxt["close"])
    day_ret = current["day_ret"]
    return {
        "date": _iso(current["date"]),
        "next_date": _iso(nxt["date"]),
        "next_ret": next_close / close - 1.0,
        "close": close,
        "next_close": next_close,
        "day_ret": None if pd.isna(day_ret) else float(day_ret),
    }


def _iso(value: object) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value)[:10]


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))
