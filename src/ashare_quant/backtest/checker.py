"""独立复核成交记录，避免回测引擎自己证明自己。"""

from __future__ import annotations

import math
from datetime import date

import pandas as pd

from ashare_quant.backtest.rules import compute_fees, limit_block_reason
from ashare_quant.config import FeeConfig
from ashare_quant.models import as_date, bars_from_frame, listed_on, notional, symbol_meta


def audit_fills(
    fills: pd.DataFrame,
    bars: pd.DataFrame,
    symbols: pd.DataFrame,
    *,
    participation_rate: float,
    fees: FeeConfig,
    fill_price: str,
) -> list[str]:
    """按交易日重放。送转在当天成交前调整股数，这样隔日卖出才对得上。"""
    del fill_price  # 复核用的是成交记录里的价格，模式只保留在调用签名里
    if fills is None or fills.empty:
        return []
    lookup = bars_from_frame(bars)
    meta = symbol_meta(symbols)
    ordered = fills.copy()
    ordered["date"] = ordered["date"].map(as_date)
    by_day: dict[date, list[dict]] = {}
    for record in ordered.to_dict("records"):
        by_day.setdefault(record["date"], []).append(record)
    days = sorted({bar.date for bar in lookup.values()} | set(by_day))
    holdings: dict[str, int] = {}
    violations: list[str] = []
    for day in days:
        for name, shares in list(holdings.items()):
            bar = lookup.get((day, name))
            if bar is not None and bar.split_ratio not in (1, 1.0):
                holdings[name] = int(round(shares * bar.split_ratio))
        sellable = dict(holdings)
        for record in by_day.get(day, []):
            _audit_one(
                record,
                day,
                lookup,
                meta,
                holdings,
                sellable,
                participation_rate,
                fees,
                violations,
            )
    return violations


def _audit_one(record, day, lookup, meta, holdings, sellable, participation_rate, fees, violations) -> None:
    symbol = str(record["symbol"])
    side = str(record["side"])
    quantity = int(record["quantity"])
    bar = lookup.get((day, symbol))
    info = meta.get(symbol)
    if quantity <= 0:
        violations.append(f"{day} {symbol} 成交数量不是正数")
        return
    if info is None:
        violations.append(f"{day} {symbol} 缺少主数据")
        return
    if bar is None:
        violations.append(f"{day} {symbol} 没有行情却成交")
        return
    if not listed_on(info, day):
        violations.append(f"{day} {symbol} 未上市或已退市仍成交")
    if bar.is_suspended or bar.volume <= 0:
        violations.append(f"{day} {symbol} 停牌或无量仍成交")
    blocked = limit_block_reason(bar, side, float(record["price"]))
    if blocked:
        violations.append(f"{day} {symbol} {side} 触发{blocked}仍成交")
    cap = int(math.floor(bar.volume * participation_rate))
    if quantity > cap:
        violations.append(f"{day} {symbol} 成交 {quantity} 超过参与率上限 {cap}")
    if side == "sell":
        available = sellable.get(symbol, 0)
        if quantity > available:
            violations.append(f"{day} {symbol} 卖出 {quantity} 超过 T+1 可卖 {available}")
        holdings[symbol] = holdings.get(symbol, 0) - quantity
        sellable[symbol] = available - quantity
    elif side == "buy":
        lot = info["lot_size"]
        if lot and quantity % lot != 0:
            violations.append(f"{day} {symbol} 买入 {quantity} 不是 {lot} 的整数倍")
        holdings[symbol] = holdings.get(symbol, 0) + quantity
    else:
        violations.append(f"{day} {symbol} 未知方向 {side}")
    commission, stamp, transfer = compute_fees(
        notional(float(record["price"]), quantity),
        side,
        info["asset_type"],
        fees,
    )
    if abs(float(record["commission"]) - commission) > 0.02:
        violations.append(f"{day} {symbol} 佣金 {record['commission']} 与重算 {commission} 不一致")
    if abs(float(record["stamp_tax"]) - stamp) > 0.02:
        violations.append(f"{day} {symbol} 印花税 {record['stamp_tax']} 与重算 {stamp} 不一致")
    if abs(float(record["transfer_fee"]) - transfer) > 0.02:
        violations.append(f"{day} {symbol} 过户费 {record['transfer_fee']} 与重算 {transfer} 不一致")
    if holdings.get(symbol, 0) < 0:
        violations.append(f"{day} {symbol} 持仓被卖成负数")
