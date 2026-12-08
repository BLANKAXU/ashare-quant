"""通达信口径 KDJ，以及 J 下穿 0 之后的持有样本。

价格用调用方给出的高低收，本模块不乘 adj_factor。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def kdj_tdx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
    init_kd: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """与 scripts/verification 里的独立递推同一公式，便于第二路径对账。

    RSV 窗口不满 N 日为缺失。最高价等于最低价时沿用上一根有效 RSV。
    K、D 从 init_kd（默认 50）起递推。J = 3K - 2D。
    """
    if n < 1 or m1 < 1 or m2 < 1:
        raise ValueError("KDJ 的 n、m1、m2 必须 >= 1")
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    length = len(close)
    rsv = np.full(length, np.nan, dtype=float)
    k = np.full(length, np.nan, dtype=float)
    d = np.full(length, np.nan, dtype=float)
    for i in range(length):
        if i + 1 < n:
            continue
        window_h = high[i + 1 - n : i + 1]
        window_l = low[i + 1 - n : i + 1]
        hhv = float(np.max(window_h))
        llv = float(np.min(window_l))
        denom = hhv - llv
        if denom > 0:
            rsv[i] = (float(close[i]) - llv) / denom * 100.0
        else:
            rsv[i] = rsv[i - 1] if i > 0 and not np.isnan(rsv[i - 1]) else np.nan
    prev_k = float(init_kd)
    prev_d = float(init_kd)
    for i in range(length):
        if np.isnan(rsv[i]):
            continue
        cur_k = prev_k * (m1 - 1) / m1 + rsv[i] / m1
        cur_d = prev_d * (m2 - 1) / m2 + cur_k / m2
        k[i] = cur_k
        d[i] = cur_d
        prev_k, prev_d = cur_k, cur_d
    j = 3.0 * k - 2.0 * d
    return rsv, k, d, j


def j_cross_below_zero(j: np.ndarray) -> list[int]:
    """J 从 >= 0 下穿到 < 0 的下标。缺失值不算下穿。"""
    values = np.asarray(j, dtype=float)
    out: list[int] = []
    for i in range(1, len(values)):
        prev = values[i - 1]
        cur = values[i]
        if np.isnan(prev) or np.isnan(cur):
            continue
        if prev >= 0 and cur < 0:
            out.append(i)
    return out


def attach_kdj(trade: pd.DataFrame, *, n: int = 9, m1: int = 3, m2: int = 3) -> pd.DataFrame:
    frame = trade.reset_index(drop=True).copy()
    rsv, k, d, j = kdj_tdx(
        frame["high"].to_numpy(dtype=float),
        frame["low"].to_numpy(dtype=float),
        frame["close"].to_numpy(dtype=float),
        n=n,
        m1=m1,
        m2=m2,
    )
    frame["rsv"] = rsv
    frame["k"] = k
    frame["d"] = d
    frame["j"] = j
    return frame


def holding_trades(frame: pd.DataFrame, signal_indexes: list[int], hold_days: int) -> pd.DataFrame:
    """信号日收盘后可知。下一根可成交 K 线开盘买入，买入日计为第 1 日，第 hold_days 日收盘卖出。

    卖出日落在样本外的信号丢弃，不计入 n。收益 = 卖出收盘 / 买入开盘 - 1。
    """
    if hold_days < 1:
        raise ValueError("hold_days 必须 >= 1")
    columns = ["signal_date", "buy_date", "sell_date", "buy_open", "sell_price", "ret"]
    rows: list[dict] = []
    length = len(frame)
    for index in signal_indexes:
        buy = index + 1
        sell = buy + hold_days - 1
        if buy >= length or sell >= length:
            continue
        buy_open = float(frame.iloc[buy]["open"])
        sell_price = float(frame.iloc[sell]["close"])
        if not np.isfinite(buy_open) or buy_open == 0 or not np.isfinite(sell_price):
            continue
        rows.append(
            {
                "signal_date": _iso(frame.iloc[index]["date"]),
                "buy_date": _iso(frame.iloc[buy]["date"]),
                "sell_date": _iso(frame.iloc[sell]["date"]),
                "buy_open": buy_open,
                "sell_price": sell_price,
                "ret": sell_price / buy_open - 1.0,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def series_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "date": [_iso(value) for value in frame["date"].tolist()],
            "open": frame["open"].astype(float).to_numpy(),
            "high": frame["high"].astype(float).to_numpy(),
            "low": frame["low"].astype(float).to_numpy(),
            "close": frame["close"].astype(float).to_numpy(),
            "volume": frame["volume"].astype(float).to_numpy(),
            "rsv": frame["rsv"].to_numpy(dtype=float),
            "k": frame["k"].to_numpy(dtype=float),
            "d": frame["d"].to_numpy(dtype=float),
            "j": frame["j"].to_numpy(dtype=float),
        }
    )
    return out


def _iso(value: object) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value)[:10]
