"""A 股成交规则：T+1、涨跌停、停牌、费用、参与率、复权现金调整。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from ashare_quant.config import FeeConfig
from ashare_quant.models import Bar, decimal_of, notional, price_ticks, round_money


def limit_block_reason(bar: Bar, side: str, reference_price: float) -> str | None:
    """一字板直接拒绝。开盘或指定成交价贴在涨跌停价上时也不假定能成交。"""
    if side == "buy":
        limit = bar.limit_up
        if limit is None:
            return "涨跌停价缺失"
        limit_tick = price_ticks(limit)
        if limit_tick is None:
            return None
        if price_ticks(bar.high) == limit_tick and price_ticks(bar.low) == limit_tick:
            return "一字涨停"
        if price_ticks(reference_price) is not None and price_ticks(reference_price) >= limit_tick:
            return "涨停价无法买入"
        return None
    if side == "sell":
        limit = bar.limit_down
        if limit is None:
            return "涨跌停价缺失"
        limit_tick = price_ticks(limit)
        if limit_tick is None:
            return None
        if price_ticks(bar.high) == limit_tick and price_ticks(bar.low) == limit_tick:
            return "一字跌停"
        if price_ticks(reference_price) is not None and price_ticks(reference_price) <= limit_tick:
            return "跌停价无法卖出"
        return None
    raise ValueError(f"未知方向: {side}")


def reference_price(bar: Bar, fill_price: str) -> float | None:
    if fill_price == "next_open":
        price = bar.open
    elif fill_price == "next_close":
        price = bar.close
    elif fill_price == "next_vwap":
        if bar.volume <= 0 or bar.amount <= 0:
            return None
        price = bar.amount / bar.volume
    else:
        raise ValueError(f"未知成交价模式: {fill_price}")
    if price is None or not math.isfinite(price) or price <= 0:
        return None
    return float(price)


def apply_slippage(price: float, side: str, slippage_bps: float) -> float:
    if slippage_bps == 0:
        return price
    move = slippage_bps / 10_000.0
    if side == "buy":
        return price * (1 + move)
    return price * (1 - move)


def compute_fees(notional_amount: Decimal, side: str, asset_type: str, fee: FeeConfig) -> tuple[float, float, float]:
    """返回 (佣金, 印花税, 过户费)，单位元，已四舍五入到分。"""
    if notional_amount <= 0:
        return 0.0, 0.0, 0.0
    commission = notional_amount * decimal_of(fee.commission_rate)
    minimum = decimal_of(fee.commission_min)
    if commission < minimum:
        commission = minimum
    commission = commission.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if asset_type == "stock" and side == "sell":
        stamp = (notional_amount * decimal_of(fee.stamp_tax_rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    else:
        stamp = Decimal("0.00")
    transfer = (notional_amount * decimal_of(fee.transfer_fee_rate)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(commission), float(stamp), float(transfer)


def fee_total(commission: float, stamp: float, transfer: float) -> float:
    return round_money(Decimal(str(commission)) + Decimal(str(stamp)) + Decimal(str(transfer)))


def corporate_action_cash(
    shares: int,
    prev_close: float,
    prev_factor: float,
    open_price: float,
    factor: float,
    split_ratio: float,
) -> tuple[int, float]:
    """送转改变股数；复权因子跳变带来的现金流（现金红利）记到现金。

    后复权价格连续时，除权日前市值与除权日开盘市值加现金红利一致。
    没有送转比例时 split_ratio 必须为 1。不能只靠复权因子反推股数。
    """
    split = split_ratio if split_ratio and split_ratio > 0 else 1.0
    new_shares = int(round(shares * split))
    if (
        shares <= 0
        or prev_close <= 0
        or prev_factor <= 0
        or open_price <= 0
        or factor <= 0
    ):
        return new_shares, 0.0
    hfq_prev = prev_close * prev_factor
    hfq_open = open_price * factor
    economic = shares * prev_close * (hfq_open / hfq_prev)
    raw_value = new_shares * open_price
    return new_shares, round_money(economic - raw_value)


def target_shares(weight: float, equity: float, price: float, lot_size: int) -> int:
    if weight <= 0 or equity <= 0 or price <= 0 or lot_size <= 0:
        return 0
    raw = int(math.floor(weight * equity / price + 1e-9))
    return (raw // lot_size) * lot_size


@dataclass
class Execution:
    filled_qty: int = 0
    price: float = 0.0
    notional: float = 0.0
    commission: float = 0.0
    stamp_tax: float = 0.0
    transfer_fee: float = 0.0
    rejected_qty: int = 0
    reason: str | None = None

    @property
    def fee_total(self) -> float:
        return fee_total(self.commission, self.stamp_tax, self.transfer_fee)


def _reject(quantity: int, reason: str) -> Execution:
    return Execution(rejected_qty=quantity, reason=reason)


def try_fill(
    *,
    side: str,
    quantity: int,
    bar: Bar,
    sellable: int,
    cash: float,
    lot_size: int,
    asset_type: str,
    listed: bool,
    fill_price: str,
    participation_rate: float,
    fees: FeeConfig,
    slippage_bps: float = 0.0,
    allow_odd_lot: bool = False,
) -> Execution:
    """尝试成交。买入必须整手；卖出清仓可以带零股。今日买入的股份不在 sellable 里。"""
    desired = int(quantity)
    if desired <= 0:
        return _reject(0, "数量为0")
    if not listed:
        return _reject(desired, "退市或未上市")
    if bar.is_suspended:
        return _reject(desired, "停牌")
    if bar.volume <= 0:
        return _reject(desired, "无量")
    ref = reference_price(bar, fill_price)
    if ref is None:
        return _reject(desired, "无价格")
    blocked = limit_block_reason(bar, side, ref)
    if blocked:
        return _reject(desired, blocked)

    reasons: list[str] = []
    qty = desired
    if side == "sell" and qty > sellable:
        reasons.append("T+1可卖不足")
        qty = max(int(sellable), 0)
    if side == "buy" or not allow_odd_lot:
        qty = (qty // lot_size) * lot_size

    cap = int(math.floor(bar.volume * participation_rate))
    if side == "buy" or not allow_odd_lot:
        cap = (cap // lot_size) * lot_size
    if cap <= 0 or qty <= 0:
        reason = reasons[0] if reasons else "流动性上限"
        if cap <= 0 and "流动性上限" not in reason:
            reason = "流动性上限" if not reasons else reason
        if qty <= 0 and not reasons:
            reason = "不足一手"
        return _reject(desired, reason)
    if qty > cap:
        reasons.append("流动性上限")
        qty = cap

    price = apply_slippage(ref, side, slippage_bps)
    if side == "buy":
        while qty > 0:
            gross = notional(price, qty)
            commission, stamp, transfer = compute_fees(gross, side, asset_type, fees)
            cost = float(gross.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) + fee_total(
                commission, stamp, transfer
            )
            if cost <= cash + 1e-9:
                break
            reasons.append("现金不足")
            qty -= lot_size
        if qty <= 0:
            return _reject(desired, "现金不足")
    else:
        gross = notional(price, qty)
        commission, stamp, transfer = compute_fees(gross, side, asset_type, fees)

    gross = notional(price, qty)
    commission, stamp, transfer = compute_fees(gross, side, asset_type, fees)
    filled_notional = float(gross.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    rejected = desired - qty
    reason = ";".join(dict.fromkeys(reasons)) if rejected > 0 and reasons else None
    return Execution(
        filled_qty=qty,
        price=price,
        notional=filled_notional,
        commission=commission,
        stamp_tax=stamp,
        transfer_fee=transfer,
        rejected_qty=max(rejected, 0),
        reason=reason,
    )
