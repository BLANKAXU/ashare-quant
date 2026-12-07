"""Qlib 研究接口。默认回测不依赖它；安装 pyqlib 后可以导出 bin 并计算表达式。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ashare_quant.models import as_date

# 与 pandas 因子对应的 Qlib 表达式。$factor 是后复权因子，不是前复权价格。
QLIB_EXPRESSIONS = {
    "momentum_20": "($close*$factor)/Ref($close*$factor, 20)-1",
    "reversal_5": "-(($close*$factor)/Ref($close*$factor, 5)-1)",
}


def qlib_status() -> dict:
    try:
        import qlib
    except Exception as exc:  # noqa: BLE001  可选依赖，失败要告诉调用方原因
        return {"available": False, "reason": str(exc)}
    return {"available": True, "version": getattr(qlib, "__version__", "unknown")}


def to_qlib_instrument(symbol: str) -> str:
    code, exchange = symbol.split(".")
    return f"{exchange}{code}".upper()


def export_qlib_bundle(bars: pd.DataFrame, symbols: pd.DataFrame, calendar: list[date], dest: Path) -> Path:
    """写成 Qlib 的 calendar / instruments / features 目录。特征按交易日对齐，缺失日记 NaN。"""
    dest = Path(dest)
    calendar_dates = [as_date(day) for day in calendar]
    calendar_dates = [day for day in calendar_dates if day is not None]
    (dest / "calendars").mkdir(parents=True, exist_ok=True)
    (dest / "instruments").mkdir(parents=True, exist_ok=True)
    (dest / "calendars" / "day.txt").write_text("\n".join(day.isoformat() for day in calendar_dates) + "\n", encoding="utf-8")
    index = {day: position for position, day in enumerate(calendar_dates)}
    frame = bars.copy()
    frame["date"] = frame["date"].map(as_date)
    listed = []
    for record in symbols.to_dict("records"):
        symbol = str(record["symbol"])
        symbol_bars = frame[frame["symbol"] == symbol].sort_values("date")
        if symbol_bars.empty:
            continue
        start = symbol_bars["date"].iloc[0]
        end = symbol_bars["date"].iloc[-1]
        listed.append(f"{to_qlib_instrument(symbol)}\t{start.isoformat()}\t{end.isoformat()}")
        instrument = to_qlib_instrument(symbol).lower()
        folder = dest / "features" / instrument
        folder.mkdir(parents=True, exist_ok=True)
        by_date = symbol_bars.drop_duplicates("date").set_index("date")
        start_index = index[start]
        length = index[end] - start_index + 1
        fields = {
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
            "factor": "adj_factor",
        }
        for field, column in fields.items():
            values = np.full(length, np.nan, dtype="<f4")
            for day, row in by_date.iterrows():
                offset = index[day] - start_index
                if 0 <= offset < length:
                    values[offset] = np.float32(row[column])
            payload = np.hstack([np.float32(start_index), values]).astype("<f4")
            payload.tofile(folder / f"{field}.day.bin")
    (dest / "instruments" / "all.txt").write_text("\n".join(listed) + "\n", encoding="utf-8")
    return dest


def qlib_risk_analysis(returns: pd.Series) -> dict | None:
    """调用 Qlib 的 risk_analysis。它默认按求和累计、一年 238 个交易日，和本仓库指标不同。"""
    status = qlib_status()
    if not status["available"]:
        return None
    from qlib.contrib.evaluate import risk_analysis

    cleaned = returns.dropna().astype(float)
    if cleaned.empty:
        return None
    analysis = risk_analysis(cleaned, freq="day", mode="product")
    flat = {}
    if isinstance(analysis, pd.DataFrame):
        series = analysis.iloc[:, 0]
    else:
        series = analysis
    for key, value in series.items():
        flat[str(key)] = float(value)
    flat["qlib_version"] = status["version"]
    flat["note"] = "Qlib product 模式，年化系数沿用其日频 scaler"
    return flat


def qlib_reference_close(provider_uri: Path, instrument: str) -> pd.DataFrame | None:
    """用 Qlib 表达式读出收盘和滞后一期，便于和 pandas 因子对照。未安装时返回 None。"""
    if not qlib_status()["available"]:
        return None
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(provider_uri), region=REG_CN)
    return D.features([instrument], ["$close", "Ref($close, 1)"], freq="day")
