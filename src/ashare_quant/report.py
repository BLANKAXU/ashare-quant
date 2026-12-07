"""绩效指标与中文研究报告。回测结果不是收益承诺。"""

from __future__ import annotations

import math

import pandas as pd

from ashare_quant.config import BacktestConfig
from ashare_quant.models import round_money
from ashare_quant.universe import active_symbols, pit_symbols


def max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return 0.0
    peak = nav.cummax()
    drawdown = nav / peak - 1
    return float(drawdown.min())


def performance_metrics(nav: pd.DataFrame, fills: pd.DataFrame, config: BacktestConfig) -> dict:
    if nav.empty:
        return {}
    values = nav["nav"].astype(float)
    returns = values.pct_change().fillna(0.0)
    total = float(values.iloc[-1] / values.iloc[0] - 1) if values.iloc[0] else math.nan
    periods = max(len(values) - 1, 1)
    annualized = (1 + total) ** (config.annualization / periods) - 1 if total > -1 else math.nan
    vol_sample = returns.iloc[1:] if len(returns) > 1 else returns
    volatility = float(vol_sample.std(ddof=0) * math.sqrt(config.annualization)) if len(vol_sample) else math.nan
    sharpe = (
        (annualized - config.risk_free_rate) / volatility
        if volatility and math.isfinite(volatility) and volatility > 0 and math.isfinite(annualized)
        else math.nan
    )
    rebalance_days = nav[nav["rebalance"].astype(bool)] if "rebalance" in nav.columns else nav.iloc[0:0]
    avg_turnover = float(rebalance_days["turnover"].mean()) if len(rebalance_days) else 0.0
    if fills is None or fills.empty:
        commission = stamp = transfer = 0.0
    else:
        commission = float(fills["commission"].sum())
        stamp = float(fills["stamp_tax"].sum())
        transfer = float(fills["transfer_fee"].sum())
    return {
        "start_nav": round_money(values.iloc[0]),
        "end_nav": round_money(values.iloc[-1]),
        "total_return": total,
        "annualized_return": annualized,
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(values),
        "avg_exposure": float(nav["exposure"].mean()),
        "avg_holdings": float(nav["n_holdings"].mean()),
        "avg_turnover": avg_turnover,
        "total_cost": round_money(commission + stamp + transfer),
        "commission": round_money(commission),
        "stamp_tax": round_money(stamp),
        "transfer_fee": round_money(transfer),
        "n_fills": int(0 if fills is None else len(fills)),
        "n_days": int(len(nav)),
    }


def equal_weight_benchmark(
    bars: pd.DataFrame,
    constituents: pd.DataFrame,
    symbols: pd.DataFrame,
    index_code: str,
    calendar: list,
) -> pd.Series:
    """不含费用的时点等权收益，只作参照，不是可交易基准。"""
    frame = bars.copy()
    frame["hfq_close"] = frame["close"].astype(float) * frame["adj_factor"].astype(float)
    lookup = {
        (row["date"], row["symbol"]): (float(row["hfq_close"]), bool(row["is_suspended"]))
        for row in frame.to_dict("records")
    }
    nav = []
    level = 1.0
    previous = None
    for day in calendar:
        if previous is None:
            nav.append(level)
            previous = day
            continue
        names = active_symbols(symbols, day, pit_symbols(constituents, index_code, day))
        returns = []
        for symbol in names:
            today = lookup.get((day, symbol))
            prev = lookup.get((previous, symbol))
            if today is None or prev is None:
                continue
            if today[1] or prev[1] or prev[0] <= 0:
                continue
            returns.append(today[0] / prev[0] - 1)
        if returns:
            level *= 1 + sum(returns) / len(returns)
        nav.append(level)
        previous = day
    return pd.Series(nav, index=list(calendar), name="benchmark_nav")


def render_report(
    *,
    meta: dict,
    metrics: dict,
    config: BacktestConfig,
    rejects: pd.DataFrame,
    qlib_risk: dict | None,
) -> str:
    def pct(value: float) -> str:
        if value is None or not math.isfinite(value):
            return "—"
        return f"{value * 100:.2f}%"

    def num(value: float) -> str:
        if value is None or not math.isfinite(value):
            return "—"
        return f"{value:,.2f}"

    reason_lines = "无"
    if rejects is not None and not rejects.empty:
        counts = rejects["reason"].fillna("").value_counts()
        reason_lines = "\n".join(f"- {reason}: {int(count)}" for reason, count in counts.items())
    qlib_text = "未安装 pyqlib，已跳过。默认研究路径不依赖它。"
    if qlib_risk:
        qlib_text = ", ".join(f"{key}={value}" for key, value in qlib_risk.items())
    return f"""# A 股研究回测报告

本报告由研究回测生成，**不构成投资建议，不承诺收益**。策略 `{config.strategy_name}` 只是说明性多因子例子。真实行情回测也不是历史业绩承诺；夹具行情则是合成数据。

## 实验

- 运行编号: {meta.get("run_id")}
- 数据版本: {meta.get("dataset_name")} ({meta.get("dataset_source")})
- 数据哈希: `{meta.get("dataset_hash")}`
- 数据说明: {meta.get("dataset_note") or ("合成夹具" if meta.get("dataset_source") == "fixture" else "见入库备注")}
- 代码版本: {meta.get("code_version")}
- Git: {meta.get("git_commit")}
- 随机种子: {config.seed}
- 信号指数: {config.index_code}
- 区间: {meta.get("start")} 至 {meta.get("end")}

## 成交假设

- 频率: 日线。信号使用截至 t 日收盘已经可知的数据，**t 日信号在下一交易日**按 `{config.fill_price}` 尝试成交。
- T+1: 当日买入不可当日卖出。
- 涨跌停: 一字板不成交；成交价贴在涨停价上的买单、贴在跌停价上的卖单也不假定成交。涨跌停价缺失时不成交。除权日用未复权除权参考价，不用前一未复权收盘价直接外推。
- 停牌、退市、无量: 不成交。退市后持仓按最后收盘价冻结，不从历史股票池删除。
- 费用: 佣金费率 {config.fees.commission_rate:.6f}，最低 {config.fees.commission_min:.2f} 元；股票卖出印花税 {config.fees.stamp_tax_rate:.6f}；过户费 {config.fees.transfer_fee_rate:.6f}。ETF 不收印花税。
- 流动性: 单日成交不超过当日成交量的 {config.participation_rate:.0%}。
- 换手: 单边换手上限 {config.max_one_way_turnover:.0%}。单边换手定义为买入权重与卖出权重的较大者。
- 复权: 收益使用后复权价格；涨跌停判断使用未复权价格。现金红利通过复权因子差额记入现金。送转必须提供 split_ratio，不能单靠复权因子反推股数。

## 结果

| 指标 | 数值 |
| --- | --- |
| 期初净值 | {num(metrics.get("start_nav", 0))} |
| 期末净值 | {num(metrics.get("end_nav", 0))} |
| 累计收益 | {pct(metrics.get("total_return", math.nan))} |
| 年化收益 | {pct(metrics.get("annualized_return", math.nan))} |
| 年化波动 | {pct(metrics.get("annualized_volatility", math.nan))} |
| 夏普（无风险利率 {config.risk_free_rate}） | {num(metrics.get("sharpe", math.nan))} |
| 最大回撤 | {pct(metrics.get("max_drawdown", math.nan))} |
| 平均敞口 | {pct(metrics.get("avg_exposure", math.nan))} |
| 平均持股数 | {num(metrics.get("avg_holdings", math.nan))} |
| 调仓日平均单边换手 | {pct(metrics.get("avg_turnover", math.nan))} |
| 费用合计 | {num(metrics.get("total_cost", 0))} |
| 其中佣金 | {num(metrics.get("commission", 0))} |
| 其中印花税 | {num(metrics.get("stamp_tax", 0))} |
| 其中过户费 | {num(metrics.get("transfer_fee", 0))} |
| 成交笔数 | {metrics.get("n_fills", 0)} |
| 等权参照累计收益（不含费用） | {pct(metrics.get("benchmark_return", math.nan))} |

等权参照用当时指数成分的后复权收益平均，不含费用、不模拟涨跌停，只用来看组合偏离，不是超额收益承诺。

## 未成交原因

{reason_lines}

## Qlib

{qlib_text}

Qlib 这里只做可选的风险分析和行情目录导出。A 股撮合规则以本仓库可单测的规则层为准，因为 Qlib 自带执行器没有覆盖一字板、T+1 可卖数量、印花税和参与率上限。
"""
