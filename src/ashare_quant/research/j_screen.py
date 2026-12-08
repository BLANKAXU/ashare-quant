"""截面：每只证券用自己最新一根可成交 K 线的 J，过滤 J < 阈值。

这不是 ``j_cross_below_zero`` 的持有期统计。价格不乘 adj_factor。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ashare_quant.data.providers import infer_asset_type
from ashare_quant.data.store import Dataset
from ashare_quant.experiment import git_commit
from ashare_quant.models import as_bool
from ashare_quant.research.disclosures import adjustment_text, assemble_report
from ashare_quant.research.kdj import attach_kdj
from ashare_quant.universe import is_beijing_symbol

LIST_FILE = "j_below.csv"


def latest_j_cross_section(
    bars: pd.DataFrame,
    symbols: pd.DataFrame | None,
    *,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> pd.DataFrame:
    """每个代码一行：该代码最新一根未停牌且成交量大于 0 的 K 线上的 J。

    日期是这根 K 线自己的日期，不要求全市场落在同一个交易日。
    没有可成交 K 线时 J 为缺失，仍保留该行，方便计数。
    """
    from ashare_quant.research.service import tradable_bars

    columns = [
        "symbol",
        "name",
        "exchange",
        "asset_type",
        "is_st",
        "date",
        "open",
        "high",
        "low",
        "close",
        "k",
        "d",
        "j",
        "n_tradable",
    ]
    if bars is None or bars.empty or "symbol" not in bars.columns:
        return pd.DataFrame(columns=columns)
    meta = _meta_map(symbols)
    rows: list[dict] = []
    for symbol in sorted({str(item) for item in bars["symbol"].tolist()}):
        info = meta.get(symbol, {})
        trade = tradable_bars(bars, symbol)
        base = {
            "symbol": symbol,
            "name": info.get("name") or symbol,
            "exchange": info.get("exchange") or symbol.split(".")[-1],
            "asset_type": info.get("asset_type") or infer_asset_type(symbol),
            "is_st": info.get("is_st", pd.NA),
            "date": pd.NA,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "k": np.nan,
            "d": np.nan,
            "j": np.nan,
            "n_tradable": 0 if trade is None else int(len(trade)),
        }
        if trade is None or trade.empty:
            rows.append(base)
            continue
        enriched = attach_kdj(trade, n=n, m1=m1, m2=m2)
        last = enriched.iloc[-1]
        base.update(
            {
                "date": last["date"],
                "open": float(last["open"]),
                "high": float(last["high"]),
                "low": float(last["low"]),
                "close": float(last["close"]),
                "k": _finite_or_nan(last["k"]),
                "d": _finite_or_nan(last["d"]),
                "j": _finite_or_nan(last["j"]),
                "n_tradable": int(len(enriched)),
            }
        )
        rows.append(base)
    return pd.DataFrame(rows, columns=columns)


def screen_j_below(
    cross: pd.DataFrame,
    *,
    threshold: float = 13.0,
    exclude_st: bool = True,
    exclude_bj: bool = True,
    exclude_etf: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """J 严格小于阈值，并按优先级排除 ETF、北交所、ST。

    同一只证券只记一个排除原因：ETF，其次北交所，其次 ST 未知或 ST，
    其次 J 缺失，其次 J 不低于阈值。
    """
    columns = list(cross.columns) if cross is not None and len(getattr(cross, "columns", [])) else ["symbol"]
    empty = pd.DataFrame(columns=columns)
    counts = {
        "n_scanned": 0 if cross is None else int(len(cross)),
        "n_pass": 0,
        "n_excluded_etf": 0,
        "n_excluded_bj": 0,
        "n_excluded_st": 0,
        "n_st_unknown": 0,
        "n_j_missing": 0,
        "n_j_not_below": 0,
    }
    if cross is None or cross.empty:
        return empty, counts
    reasons = [
        _reject_reason(
            row,
            threshold=threshold,
            exclude_st=exclude_st,
            exclude_bj=exclude_bj,
            exclude_etf=exclude_etf,
        )
        for row in cross.to_dict("records")
    ]
    key = {
        "etf": "n_excluded_etf",
        "bj": "n_excluded_bj",
        "st": "n_excluded_st",
        "st_unknown": "n_st_unknown",
        "j_missing": "n_j_missing",
        "j_not_below": "n_j_not_below",
    }
    for reason in reasons:
        if reason in key:
            counts[key[reason]] += 1
    passed = cross.loc[pd.Series([reason == "pass" for reason in reasons], index=cross.index)].copy()
    if not passed.empty:
        passed = passed.sort_values(["j", "symbol"]).reset_index(drop=True)
    counts["n_pass"] = int(len(passed))
    return passed, counts


def run_j_screen(
    dataset: Dataset,
    *,
    threshold: float = 13.0,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
    exclude_st: bool = True,
    exclude_bj: bool = True,
    exclude_etf: bool = True,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    if threshold != threshold:
        raise ValueError("threshold 必须是有限数")
    if n < 1 or m1 < 1 or m2 < 1:
        raise ValueError("KDJ 的 n、m1、m2 必须 >= 1")
    bars = dataset.bars
    if bars is None or bars.empty:
        raise SystemExit(f"数据集 {dataset.id} 没有行情，无法计算 J")
    cross = latest_j_cross_section(bars, dataset.symbols, n=n, m1=m1, m2=m2)
    hits, counts = screen_j_below(
        cross,
        threshold=threshold,
        exclude_st=exclude_st,
        exclude_bj=exclude_bj,
        exclude_etf=exclude_etf,
    )
    listed = _format_list(hits)
    threshold_text = _format_threshold(threshold)
    rule = f"j_lt_{threshold_text}"
    rule_text = (
        f"通达信 KDJ：N={n}，M1={m1}，M2={m2}，K/D 初值 50，J = 3K − 2D。"
        "只在未停牌且成交量大于 0 的 K 线上计算，价格不乘 adj_factor。"
        f"这是水平过滤：每只证券取自己的最后一根可成交 K 线，保留 J < {threshold_text} 的名字。"
        "不是 J 从大于等于 0 下穿到小于 0 之后的持有期统计，也不买入、不计算持有收益。"
        "各标的的日期可以不同，还没有对齐到同一个交易日。"
        "默认去掉 ETF、北交所（代码 .BJ 或 exchange 为 BJ/BSE/北京）和当前 is_st=1 的证券。"
        "is_st 缺失的证券不放进名单。J 不是有限数的证券不放进名单。"
        "费用与滑点不建模，结果不构成投资建议。"
    )
    note = (
        f"n 是名单上的证券只数，不是交易笔数。"
        f"扫描 {counts['n_scanned']} 只，"
        f"排除 ETF {counts['n_excluded_etf']}、北交所 {counts['n_excluded_bj']}、"
        f"ST {counts['n_excluded_st']}、ST 未知 {counts['n_st_unknown']}、"
        f"J 缺失 {counts['n_j_missing']}、J 不低于阈值 {counts['n_j_not_below']}"
    )
    factor = bars["adj_factor"] if "adj_factor" in bars.columns else None
    report = assemble_report(
        study="j_screen",
        title=f"J < {threshold_text} 截面（各标的最新可成交 K 线）",
        symbol="截面",
        dataset_id=dataset.id,
        dataset_source=dataset.source,
        dataset_name=dataset.name,
        dataset_hash=dataset.content_hash,
        rule=rule,
        rule_text=rule_text,
        parameters={
            "threshold": float(threshold),
            "n": int(n),
            "m1": int(m1),
            "m2": int(m2),
            "init_kd": 50,
            "exclude_st": bool(exclude_st),
            "exclude_bj": bool(exclude_bj),
            "exclude_etf": bool(exclude_etf),
        },
        n=int(counts["n_pass"]),
        adjustment=adjustment_text(dataset.source, factor),
        primary={"name": rule, "stats": {"n": int(counts["n_pass"])}},
        sample_note=note,
        git_commit=git_commit(),
        extra={
            "asof": "per_symbol_latest_tradable_bar",
            "screen_counts": counts,
            "list_file": LIST_FILE,
        },
    )
    return report, {LIST_FILE: listed}


def _reject_reason(
    row: dict,
    *,
    threshold: float,
    exclude_st: bool,
    exclude_bj: bool,
    exclude_etf: bool,
) -> str:
    symbol = str(row.get("symbol") or "")
    asset = str(row.get("asset_type") or "") or infer_asset_type(symbol)
    if exclude_etf and asset == "etf":
        return "etf"
    exchange = row.get("exchange")
    exchange_label = None if _missing(exchange) else str(exchange)
    if exclude_bj and is_beijing_symbol(symbol, exchange_label):
        return "bj"
    if exclude_st:
        bucket = _st_bucket(row.get("is_st"))
        if bucket == "unknown":
            return "st_unknown"
        if bucket == "st":
            return "st"
    j_value = pd.to_numeric(row.get("j"), errors="coerce")
    if _missing(j_value) or not np.isfinite(float(j_value)):
        return "j_missing"
    if not (float(j_value) < float(threshold)):
        return "j_not_below"
    return "pass"


def _st_bucket(value) -> str:
    if _missing(value):
        return "unknown"
    return "st" if as_bool(value) else "ok"


def _missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _finite_or_nan(value) -> float:
    number = pd.to_numeric(value, errors="coerce")
    if _missing(number) or not np.isfinite(float(number)):
        return float("nan")
    return float(number)


def _meta_map(symbols: pd.DataFrame | None) -> dict[str, dict]:
    if symbols is None or symbols.empty or "symbol" not in symbols.columns:
        return {}
    has_st = "is_st" in symbols.columns
    meta: dict[str, dict] = {}
    for record in symbols.to_dict("records"):
        symbol = str(record["symbol"])
        meta[symbol] = {
            "name": str(record.get("name") or symbol),
            "exchange": str(record.get("exchange") or symbol.split(".")[-1]),
            "asset_type": str(record.get("asset_type") or infer_asset_type(symbol)),
            "is_st": record.get("is_st") if has_st else pd.NA,
        }
    return meta


def _format_list(hits: pd.DataFrame) -> pd.DataFrame:
    columns = ["symbol", "name", "exchange", "asset_type", "is_st", "date", "close", "k", "d", "j"]
    if hits is None or hits.empty:
        return pd.DataFrame(columns=columns)
    out = hits.copy()
    out["date"] = [_iso(value) for value in out["date"].tolist()]
    out["is_st"] = [1 if as_bool(value) else 0 for value in out["is_st"].tolist()]
    return out[columns].reset_index(drop=True)


def _iso(value: object) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value)[:10]


def _format_threshold(threshold: float) -> str:
    return f"{float(threshold):g}"
