"""截面打分、等权约束与单边换手限制。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ashare_quant.config import BacktestConfig
from ashare_quant.models import as_date
from ashare_quant.universe import active_symbols, pit_symbols


def cross_section_z(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=values.index)
    deviation = float(valid.std(ddof=0))
    if deviation < 1e-12:
        return pd.Series(0.0, index=values.index)
    center = float(valid.mean())
    return (numeric - center) / deviation


def composite_scores(
    factors: pd.DataFrame,
    bars: pd.DataFrame,
    symbols: pd.DataFrame,
    constituents: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    """只在信号日可交易、已上市且属于当时指数成分的证券上打分。

    某个因子当天没有任何有效值时不参与打分。所有因子都没有有效值时，当天不产生信号，
    避免把整列缺失当成可以交易的平分。
    """
    if factors.empty:
        return pd.DataFrame(columns=["date", "symbol", "score"])
    tradable: set[tuple[date, str]] = set()
    for record in bars.to_dict("records"):
        day_key = as_date(record["date"])
        if day_key is None:
            continue
        if not bool(record["is_suspended"]) and float(record["volume"]) > 0:
            tradable.add((day_key, str(record["symbol"])))

    rows: list[dict] = []
    weights = config.factor_weights
    for raw_day, day_frame in factors.groupby("date", sort=True):
        day = as_date(raw_day)
        if day is None:
            continue
        universe = pit_symbols(constituents, config.index_code, day)
        universe = active_symbols(symbols, day, universe)
        universe = {symbol for symbol in universe if (day, symbol) in tradable}
        scoped = day_frame[day_frame["symbol"].isin(universe)].copy()
        if scoped.empty:
            continue
        scoped = scoped.drop_duplicates(subset=["symbol"]).set_index("symbol")
        score = pd.Series(0.0, index=scoped.index)
        used = False
        for name, weight in weights.items():
            if name not in scoped.columns or weight == 0:
                continue
            numeric = pd.to_numeric(scoped[name], errors="coerce")
            if int(numeric.notna().sum()) < 1:
                continue
            used = True
            standardized = cross_section_z(scoped[name]).reindex(scoped.index).fillna(0.0)
            score = score.add(standardized * float(weight), fill_value=0.0)
        if not used:
            continue
        for symbol, value in score.items():
            rows.append({"date": day, "symbol": symbol, "score": float(value)})
    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "score"])
    return pd.DataFrame(rows)


def equal_weight_targets(
    scores: pd.Series,
    *,
    top_n: int,
    max_weight: float,
    gross_exposure: float,
    seed: int,
    day: date,
) -> dict[str, float] | None:
    """等权前 N。并列时用种子打散，保证同参数同数据得到同一组合。"""
    series = scores.dropna().astype(float)
    if series.empty:
        return None
    rng = np.random.default_rng(seed + day.toordinal())
    jitter = pd.Series(rng.uniform(0, 1e-9, size=len(series)), index=series.index)
    ranked = (series + jitter).sort_values(ascending=False)
    picked = ranked.head(top_n)
    count = len(picked)
    if count == 0:
        return None
    weight = min(max_weight, gross_exposure / count)
    if weight <= 0:
        return None
    return {str(symbol): float(weight) for symbol in picked.index}


def limit_turnover(
    current: dict[str, float],
    target: dict[str, float],
    max_one_way: float,
) -> dict[str, float]:
    """单边换手 = max(买入权重, 卖出权重)。超过上限时按比例缩小调仓。"""
    keys = set(current) | set(target)
    current_w = {key: float(current.get(key, 0.0)) for key in keys}
    target_w = {key: float(target.get(key, 0.0)) for key in keys}
    buys = sum(max(target_w[key] - current_w[key], 0.0) for key in keys)
    sells = sum(max(current_w[key] - target_w[key], 0.0) for key in keys)
    one_way = max(buys, sells)
    if one_way <= max_one_way + 1e-12 or one_way <= 0:
        return target_w
    scale = max_one_way / one_way
    return {key: current_w[key] + (target_w[key] - current_w[key]) * scale for key in keys}
