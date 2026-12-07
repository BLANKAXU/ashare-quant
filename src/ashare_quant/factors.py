"""价格成交因子与基本面因子。t 日因子只用 t 日及以前已经可知的数据。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.models import as_date, normalize_bars


def disclosure_deadline(report_period: date) -> date | None:
    """标准报告期的法定披露截止日。年报、一季报为 4 月 30 日，半年报为 8 月 31 日，三季报为 10 月 31 日。"""
    if report_period.month == 12 and report_period.day == 31:
        return date(report_period.year + 1, 4, 30)
    if report_period.month == 3 and report_period.day == 31:
        return date(report_period.year, 4, 30)
    if report_period.month == 6 and report_period.day == 30:
        return date(report_period.year, 8, 31)
    if report_period.month == 9 and report_period.day == 30:
        return date(report_period.year, 10, 31)
    return None


def information_date(
    report_period: date,
    announce_date: date | None,
    calendar: list[date],
    lag_sessions: int,
) -> date | None:
    """有公告日就用公告日。

    没有公告日时，不早于报告期结束后的第 lag 个交易日。标准季末还要晚于法定披露截止日，
    因为截止日当天的公告可能在收盘之后。日历没有覆盖到这个日期时，这份财报不可用。
    """
    ordered = sorted({day for day in calendar if isinstance(day, date)})
    if announce_date is not None and announce_date >= report_period:
        return announce_date
    future = [day for day in ordered if day > report_period]
    lag_date = future[lag_sessions - 1] if len(future) >= lag_sessions else None
    deadline = disclosure_deadline(report_period)
    if deadline is None:
        return lag_date
    after_deadline = [day for day in ordered if day > deadline]
    if not after_deadline:
        return None
    return max(lag_date or after_deadline[0], after_deadline[0])


def _hfq_close(bars: pd.DataFrame) -> pd.DataFrame:
    frame = normalize_bars(bars)
    frame["hfq_close"] = frame["close"] * frame["adj_factor"]
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True)


def price_volume_factors(bars: pd.DataFrame) -> pd.DataFrame:
    frame = _hfq_close(bars)
    grouped_close = frame.groupby("symbol")["hfq_close"]
    prev = grouped_close.shift(1)
    frame["ret_1"] = frame["hfq_close"] / prev - 1
    frame["reversal_5"] = -(frame["hfq_close"] / grouped_close.shift(5) - 1)
    frame["momentum_20"] = frame["hfq_close"] / grouped_close.shift(20) - 1
    frame["volatility_20"] = frame.groupby("symbol")["ret_1"].transform(
        lambda series: series.rolling(20, min_periods=20).std(ddof=0)
    )
    amount_mean = frame.groupby("symbol")["amount"].transform(
        lambda series: series.rolling(20, min_periods=20).mean()
    )
    frame["amount_ratio_20"] = frame["amount"] / amount_mean.replace(0, pd.NA)
    suspended = frame["is_suspended"] | (frame["volume"] <= 0)
    for column in ("reversal_5", "momentum_20", "volatility_20", "amount_ratio_20"):
        frame.loc[suspended, column] = pd.NA
    return frame[
        ["date", "symbol", "reversal_5", "momentum_20", "volatility_20", "amount_ratio_20", "close"]
    ].copy()


def fundamental_events(
    fundamentals: pd.DataFrame,
    calendar: list[date],
    lag_sessions: int,
) -> pd.DataFrame:
    columns = ["symbol", "report_period", "announce_date", "available_date", "bps"]
    if fundamentals is None or fundamentals.empty:
        return pd.DataFrame(columns=columns)
    frame = fundamentals.copy()
    frame["symbol"] = frame["symbol"].astype(str)
    frame["report_period"] = frame["report_period"].map(as_date)
    if "announce_date" not in frame.columns:
        frame["announce_date"] = None
    frame["announce_date"] = frame["announce_date"].map(as_date)
    frame["bps"] = pd.to_numeric(frame["bps"], errors="coerce")
    frame = frame.dropna(subset=["report_period", "bps"])
    available: list[date | None] = []
    ordered_calendar = sorted(calendar)
    for record in frame.to_dict("records"):
        available.append(
            information_date(
                record["report_period"],
                record["announce_date"],
                ordered_calendar,
                lag_sessions,
            )
        )
    frame["available_date"] = available
    frame = frame.dropna(subset=["available_date"])
    return frame[columns].sort_values(["symbol", "available_date", "report_period"]).reset_index(drop=True)


def attach_book_to_price(
    factor_frame: pd.DataFrame,
    fundamentals: pd.DataFrame,
    calendar: list[date],
    lag_sessions: int,
) -> pd.DataFrame:
    """市净率倒数用已公告每股净资产除以信号日未复权收盘价。缺失视为稍后打分时的中性值。"""
    out = factor_frame.copy()
    events = fundamental_events(fundamentals, calendar, lag_sessions)
    if events.empty:
        out["book_to_price"] = pd.NA
        return out.drop(columns=["close"])
    parts: list[pd.DataFrame] = []
    for symbol, symbol_rows in out.groupby("symbol", sort=False):
        left = symbol_rows.sort_values("date").copy()
        left["date_ts"] = pd.to_datetime(left["date"])
        right = events[events["symbol"] == symbol].sort_values(["available_date", "report_period"])
        if right.empty:
            left["bps"] = pd.NA
        else:
            right = right.copy()
            right["available_ts"] = pd.to_datetime(right["available_date"])
            merged = pd.merge_asof(
                left,
                right[["available_ts", "bps"]],
                left_on="date_ts",
                right_on="available_ts",
                direction="backward",
            )
            left = merged
        left["book_to_price"] = pd.to_numeric(left["bps"], errors="coerce") / pd.to_numeric(left["close"], errors="coerce")
        parts.append(left)
    combined = pd.concat(parts, ignore_index=True)
    suspended_missing = combined["book_to_price"].where(combined["close"] > 0)
    combined["book_to_price"] = suspended_missing
    keep = [
        "date",
        "symbol",
        "reversal_5",
        "momentum_20",
        "volatility_20",
        "amount_ratio_20",
        "book_to_price",
    ]
    return combined[keep].sort_values(["date", "symbol"]).reset_index(drop=True)


def compute_factors(
    bars: pd.DataFrame,
    fundamentals: pd.DataFrame,
    calendar: list[date],
    lag_sessions: int,
) -> pd.DataFrame:
    prices = price_volume_factors(bars)
    return attach_book_to_price(prices, fundamentals, calendar, lag_sessions)


def backward_adjusted(raw: pd.Series, factor: pd.Series) -> pd.Series:
    return raw.astype(float) * factor.astype(float)


def forward_adjusted(raw: pd.Series, factor: pd.Series) -> pd.Series:
    """前复权锚定序列最后一天。收益与后复权一致，因为锚点会约掉。"""
    hfq = backward_adjusted(raw, factor)
    anchor = float(hfq.iloc[-1])
    if anchor == 0:
        return hfq
    return hfq / anchor * float(raw.iloc[-1])
