"""事件驱动的日频回测。信号在 t 日收盘形成，最早于下一交易日按成交价模型尝试成交。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ashare_quant.backtest.rules import (
    corporate_action_cash,
    fee_total,
    target_shares,
    try_fill,
)
from ashare_quant.config import BacktestConfig
from ashare_quant.models import as_date, bars_from_frame, listed_on, round_money, symbol_meta
from ashare_quant.portfolio import equal_weight_targets, limit_turnover


def _instructions_on(instructions: pd.DataFrame, day: date) -> dict[str, float] | None:
    day_rows = instructions[instructions["date"].map(as_date) == day]
    if day_rows.empty:
        return None
    return {str(row["symbol"]): float(row["weight"]) for row in day_rows.to_dict("records")}


def _scores_on(scores: pd.DataFrame, day: date) -> pd.Series:
    day_rows = scores[scores["date"].map(as_date) == day]
    if day_rows.empty:
        return pd.Series(dtype=float)
    return day_rows.groupby("symbol")["score"].last()


def run_backtest(
    bars: pd.DataFrame,
    symbols: pd.DataFrame,
    calendar: list[date],
    config: BacktestConfig,
    scores: pd.DataFrame | None = None,
    instructions: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    lookup = bars_from_frame(bars)
    meta = symbol_meta(symbols)
    sessions: list[date] = []
    seen_sessions: set[date] = set()
    for day in calendar:
        if not isinstance(day, date) or day in seen_sessions:
            continue
        seen_sessions.add(day)
        sessions.append(day)
    if config.start is not None:
        sessions = [day for day in sessions if day >= config.start]
    if config.end is not None:
        sessions = [day for day in sessions if day <= config.end]

    cash = float(config.initial_cash)
    holdings: dict[str, int] = {}
    last_mark: dict[str, tuple[float, float]] = {}
    pending: dict[str, float] | None = None
    fills: list[dict] = []
    rejects: list[dict] = []
    nav_rows: list[dict] = []
    holding_rows: list[dict] = []

    for index, day in enumerate(sessions):
        today = {symbol: bar for (bar_day, symbol), bar in lookup.items() if bar_day == day}

        for symbol in list(holdings):
            quantity = holdings[symbol]
            bar = today.get(symbol)
            info = meta.get(symbol)
            previous = last_mark.get(symbol)
            if (
                quantity <= 0
                or bar is None
                or bar.is_suspended
                or previous is None
                or info is None
                or not listed_on(info, day)
            ):
                continue
            new_quantity, cash_delta = corporate_action_cash(
                quantity,
                previous[0],
                previous[1],
                bar.open,
                bar.adj_factor,
                bar.split_ratio,
            )
            holdings[symbol] = new_quantity
            cash = round_money(cash + cash_delta)
        holdings = {symbol: quantity for symbol, quantity in holdings.items() if quantity > 0}
        sellable = dict(holdings)

        equity_open = cash
        open_marks: dict[str, float] = {}
        for symbol, quantity in holdings.items():
            bar = today.get(symbol)
            info = meta.get(symbol)
            if bar is not None and not bar.is_suspended and info is not None and listed_on(info, day) and bar.open > 0:
                mark = bar.open
            else:
                mark = last_mark.get(symbol, (0.0, 1.0))[0]
            open_marks[symbol] = mark
            equity_open += quantity * mark
        equity_open = round_money(equity_open) if equity_open else cash

        buy_notional = 0.0
        sell_notional = 0.0
        day_cost = 0.0
        rebalance = False
        if pending is not None:
            rebalance = True
            positive = {symbol: weight for symbol, weight in pending.items() if weight > 1e-8}
            current_weights: dict[str, float] = {}
            if equity_open > 0:
                for symbol, quantity in holdings.items():
                    current_weights[symbol] = holdings[symbol] * open_marks.get(symbol, 0.0) / equity_open
            adjusted = limit_turnover(current_weights, positive, config.max_one_way_turnover)
            orders: list[tuple[str, str, int, bool]] = []
            symbols_in_play = set(holdings) | set(adjusted)
            for symbol in sorted(symbols_in_play):
                info = meta.get(symbol)
                bar = today.get(symbol)
                if info is None:
                    rejects.append(
                        {"date": day, "symbol": symbol, "side": "buy", "quantity": 0, "reason": "无主数据"}
                    )
                    continue
                price = bar.open if bar is not None and bar.open > 0 else 0.0
                desired = target_shares(adjusted.get(symbol, 0.0), equity_open, price, info["lot_size"])
                delta = desired - holdings.get(symbol, 0)
                if delta < 0:
                    orders.append((symbol, "sell", -delta, desired == 0))
                elif delta > 0:
                    orders.append((symbol, "buy", delta, False))
            orders.sort(key=lambda item: (0 if item[1] == "sell" else 1, item[0]))
            for symbol, side, quantity, allow_odd in orders:
                info = meta[symbol]
                bar = today.get(symbol)
                if bar is None:
                    rejects.append(
                        {"date": day, "symbol": symbol, "side": side, "quantity": quantity, "reason": "无行情"}
                    )
                    continue
                execution = try_fill(
                    side=side,
                    quantity=quantity,
                    bar=bar,
                    sellable=sellable.get(symbol, 0),
                    cash=cash,
                    lot_size=info["lot_size"],
                    asset_type=info["asset_type"],
                    listed=listed_on(info, day),
                    fill_price=config.fill_price,
                    participation_rate=config.participation_rate,
                    fees=config.fees,
                    slippage_bps=config.slippage_bps,
                    allow_odd_lot=allow_odd,
                )
                if execution.filled_qty > 0:
                    cost = execution.fee_total
                    if side == "buy":
                        cash = round_money(cash - execution.notional - cost)
                        holdings[symbol] = holdings.get(symbol, 0) + execution.filled_qty
                        buy_notional += execution.notional
                    else:
                        cash = round_money(cash + execution.notional - cost)
                        holdings[symbol] = holdings.get(symbol, 0) - execution.filled_qty
                        sellable[symbol] = sellable.get(symbol, 0) - execution.filled_qty
                        sell_notional += execution.notional
                    day_cost += cost
                    fills.append(
                        {
                            "date": day,
                            "symbol": symbol,
                            "side": side,
                            "quantity": execution.filled_qty,
                            "price": execution.price,
                            "notional": execution.notional,
                            "commission": execution.commission,
                            "stamp_tax": execution.stamp_tax,
                            "transfer_fee": execution.transfer_fee,
                            "note": execution.reason or "",
                        }
                    )
                if execution.rejected_qty > 0 and execution.reason:
                    rejects.append(
                        {
                            "date": day,
                            "symbol": symbol,
                            "side": side,
                            "quantity": execution.rejected_qty,
                            "reason": execution.reason,
                        }
                    )
            holdings = {symbol: quantity for symbol, quantity in holdings.items() if quantity > 0}

        market_value = 0.0
        close_marks: dict[str, float] = {}
        for symbol, quantity in holdings.items():
            bar = today.get(symbol)
            info = meta.get(symbol)
            if (
                bar is not None
                and not bar.is_suspended
                and info is not None
                and listed_on(info, day)
                and bar.close > 0
            ):
                mark = bar.close
            else:
                mark = last_mark.get(symbol, (0.0, 1.0))[0]
            close_marks[symbol] = mark
            market_value += quantity * mark
        market_value = round_money(market_value)
        nav = round_money(cash + market_value)
        exposure = market_value / nav if nav else 0.0
        one_way = 0.0
        if rebalance and equity_open > 0:
            one_way = max(buy_notional, sell_notional) / equity_open
        nav_rows.append(
            {
                "date": day,
                "nav": nav,
                "cash": round_money(cash),
                "market_value": market_value,
                "exposure": exposure,
                "n_holdings": sum(1 for quantity in holdings.values() if quantity > 0),
                "turnover": one_way,
                "rebalance": rebalance,
                "cost": round_money(day_cost),
            }
        )
        for symbol, quantity in sorted(holdings.items()):
            mark = close_marks.get(symbol, 0.0)
            value = quantity * mark
            holding_rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "shares": quantity,
                    "close": mark,
                    "market_value": round_money(value),
                    "weight": value / nav if nav else 0.0,
                }
            )

        for symbol, bar in today.items():
            info = meta.get(symbol)
            if info is None or not listed_on(info, day) or bar.is_suspended or bar.close <= 0:
                continue
            last_mark[symbol] = (bar.close, bar.adj_factor)

        if instructions is not None:
            pending = _instructions_on(instructions, day)
        elif index % config.rebalance_every == 0 and scores is not None:
            pending = equal_weight_targets(
                _scores_on(scores, day),
                top_n=config.top_n,
                max_weight=config.max_weight,
                gross_exposure=config.gross_exposure,
                seed=config.seed,
                day=day,
            )
        else:
            pending = None

    nav_frame = pd.DataFrame(nav_rows)
    fill_frame = pd.DataFrame(
        fills
        or [],
        columns=[
            "date",
            "symbol",
            "side",
            "quantity",
            "price",
            "notional",
            "commission",
            "stamp_tax",
            "transfer_fee",
            "note",
        ],
    )
    reject_frame = pd.DataFrame(rejects or [], columns=["date", "symbol", "side", "quantity", "reason"])
    holding_frame = pd.DataFrame(
        holding_rows or [],
        columns=["date", "symbol", "shares", "close", "market_value", "weight"],
    )
    if not fill_frame.empty:
        fill_frame["fee_total"] = [
            fee_total(row.commission, row.stamp_tax, row.transfer_fee) for row in fill_frame.itertuples(index=False)
        ]
    return {
        "nav": nav_frame,
        "fills": fill_frame,
        "rejects": reject_frame,
        "holdings": holding_frame,
    }
