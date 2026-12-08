"""把 KDJ / 相似日跑在本地 DataStore 上，并写成同一套报告。"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from ashare_quant.data.providers import to_exchange_symbol
from ashare_quant.data.store import DataStore, Dataset
from ashare_quant.experiment import git_commit
from ashare_quant.models import as_date
from ashare_quant.paths import runs_dir, store_dir
from ashare_quant.research.disclosures import (
    adjustment_text,
    assemble_report,
    render_report_md,
    sign_counts,
)
from ashare_quant.research.j_screen import run_j_screen
from ashare_quant.research.kdj import attach_kdj, holding_trades, j_cross_below_zero, series_frame
from ashare_quant.research.similar import screen_pm05, screen_rally_fade
from ashare_quant.research.tdx_check import run_cross_check_command

# 历史校验脚本按这些键读 report.json。正式字段仍是 primary.stats。
LEGACY_SIMILAR_KEYS = {
    "rally_fade": "PRIMARY_rally_fade",
    "pm05": "primary_pm05",
}


def tradable_bars(bars: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """与校验脚本一致：去掉停牌和无量，只留能用来对照开收盘的 K 线。"""
    frame = bars[bars["symbol"].astype(str) == symbol].copy()
    if frame.empty:
        return frame
    volume = pd.to_numeric(frame["volume"], errors="coerce").fillna(0)
    suspended = frame["is_suspended"].astype(bool)
    trade = frame.loc[~suspended & (volume > 0)].sort_values("date")
    return trade.reset_index(drop=True)


def run_kdj(
    dataset: Dataset,
    symbol: str,
    *,
    hold_days: int = 5,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    if hold_days < 1:
        raise ValueError("hold_days 必须 >= 1")
    symbol = to_exchange_symbol(symbol)
    trade = _require_trade(dataset, symbol)
    enriched = attach_kdj(trade, n=n, m1=m1, m2=m2)
    signals = j_cross_below_zero(enriched["j"].to_numpy(dtype=float))
    trades = holding_trades(enriched, signals, hold_days)
    stats = sign_counts(trades["ret"].tolist() if len(trades) else [])
    stats["mean_ret"] = stats["mean"]
    stats["median_ret"] = stats["median"]
    rule = f"cross_{hold_days}d_close"
    dropped = len(signals) - int(stats["n"])
    rule_text = (
        f"通达信 KDJ：N={n}，M1={m1}，M2={m2}，K/D 初值 50。"
        "RSV = (收盘 − N 日最低) / (N 日最高 − N 日最低) × 100；最高等于最低时沿用上一根有效 RSV。"
        "K = 前K × (M1−1)/M1 + RSV/M1，D 同理，J = 3K − 2D。"
        "只在有成交且未停牌的 K 线上计算。"
        "信号是 J 从大于等于 0 下穿到小于 0，用信号日收盘后才能知道。"
        f"主规则 {rule}：下一根可成交 K 线开盘买入，买入日计为第 1 日，第 {hold_days} 日收盘卖出。"
        "卖出日超出样本的信号不计入 n。收益 = 卖出收盘 / 买入开盘 − 1，价格不乘 adj_factor。"
    )
    note = f"J 下穿信号 {len(signals)} 个，未完成持有 {dropped} 个不计入胜率"
    report = assemble_report(
        study="kdj",
        title=f"{symbol} KDJ J 下穿 0 后持有 {hold_days} 日",
        symbol=symbol,
        dataset_id=dataset.id,
        dataset_source=dataset.source,
        dataset_name=dataset.name,
        dataset_hash=dataset.content_hash,
        rule=rule,
        rule_text=rule_text,
        parameters={"n": n, "m1": m1, "m2": m2, "hold_days": hold_days, "init_kd": 50},
        n=int(stats["n"]),
        adjustment=_adjustment(dataset, symbol),
        primary={"name": rule, "stats": stats},
        sample_note=note,
        git_commit=git_commit(),
        extra={"n_signals": len(signals), "n_dropped_incomplete": dropped},
    )
    trade_name = f"trades_primary_{rule}.csv"
    frames = {
        "kdj_series.csv": series_frame(enriched),
        trade_name: trades,
    }
    return report, frames


def run_similar_day(
    dataset: Dataset,
    symbol: str,
    rule: str,
    *,
    band: float = 0.005,
    anchor_date: date | None = None,
    rally_min: float = 0.03,
    close_max: float = 0.01,
    fade_pos: float = 0.5,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    symbol = to_exchange_symbol(symbol)
    trade = _require_trade(dataset, symbol)
    if rule == "pm05":
        pairs, meta = screen_pm05(trade, band=band, anchor_date=anchor_date)
        csv_name = "similar_primary_pm05.csv"
        if meta["anchor_date"]:
            rule_text = (
                f"规则 pm05：日收益率 = 收盘/前收 − 1。"
                f"锚定日 {meta['anchor_date']} 的日收益率为 {meta['anchor_ret']}，"
                f"筛选与它相差不超过 {band}（±{band:.2%}）的交易日，锚定日本身不进入样本。"
                "次日收益 = 下一根可成交 K 线收盘 / 当日收盘 − 1。最后一根没有次日，不计入 n。"
                "价格不乘 adj_factor。"
            )
        else:
            rule_text = (
                f"规则 pm05：在有成交且未停牌的 K 线上，日收益率 = 收盘/前收 − 1。"
                f"筛选绝对值不超过 {band}（相对前收 ±{band:.2%}）的窄幅日。"
                "次日收益 = 下一根可成交 K 线收盘 / 当日收盘 − 1。最后一根没有次日，不计入 n。"
                "价格不乘 adj_factor。"
            )
        parameters = {"band": band, "anchor_date": meta["anchor_date"]}
    elif rule == "rally_fade":
        pairs, meta = screen_rally_fade(
            trade, rally_min=rally_min, close_max=close_max, fade_pos=fade_pos
        )
        csv_name = "similar_primary_rally_fade.csv"
        rule_text = (
            "规则 rally_fade（冲高回落），只在有成交且未停牌的 K 线上："
            f"最高/前收 − 1 >= {rally_min}；收盘/前收 − 1 <= {close_max}；"
            f"最高 > 最低且 (最高 − 收盘) / (最高 − 最低) >= {fade_pos}。"
            "次日收益 = 下一根可成交 K 线收盘 / 当日收盘 − 1。最后一根没有次日，不计入 n。"
            "价格不乘 adj_factor。"
        )
        parameters = {"rally_min": rally_min, "close_max": close_max, "fade_pos": fade_pos}
    else:
        raise ValueError(f"未知相似日规则 {rule}")
    rets = pairs["next_ret"].tolist() if len(pairs) else []
    stats = sign_counts(rets)
    legacy_key = LEGACY_SIMILAR_KEYS.get(rule)
    extra = {"screen": meta}
    if legacy_key:
        extra[legacy_key] = {"next_day_stats": stats}
    report = assemble_report(
        study="similar_day",
        title=f"{symbol} 相似日 {rule}",
        symbol=symbol,
        dataset_id=dataset.id,
        dataset_source=dataset.source,
        dataset_name=dataset.name,
        dataset_hash=dataset.content_hash,
        rule=rule,
        rule_text=rule_text,
        parameters=parameters,
        n=int(stats["n"]),
        adjustment=_adjustment(dataset, symbol),
        primary={"name": rule, "stats": stats, "next_day_stats": stats},
        sample_note="有下一根可成交 K 线的命中日；收益 > 0 记为上涨",
        git_commit=git_commit(),
        extra=extra,
    )
    return report, {csv_name: pairs}


def write_study(out: Path, report: dict, frames: dict[str, pd.DataFrame]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "report.md").write_text(render_report_md(report), encoding="utf-8")
    for name, frame in frames.items():
        frame.to_csv(out / name, index=False)
    return out


def add_research_parser(subparsers: argparse._SubParsersAction) -> None:
    research = subparsers.add_parser(
        "research",
        help="KDJ、相似日、J 截面，或可选的 tdxdata 日线交叉校验",
        description=(
            "研究统计，不构成投资建议。费用与滑点不建模。"
            "价格用库内 OHLC 原值，不乘 adj_factor；AKShare 来源即未复权价。"
            "cross-check 会联网，且依赖可选包 tdxdata；没装或连不上只报告 unavailable，不写库。"
        ),
    )
    studies = research.add_subparsers(dest="study", required=True)
    kdj = studies.add_parser("kdj", help="通达信 KDJ，J 下穿 0 后持有 N 日、收盘卖出")
    _add_common(kdj)
    kdj.add_argument("--hold-days", type=int, default=5, help="买入日计为第 1 日，第 N 日收盘卖出")
    kdj.add_argument("--n", type=int, default=9, help="KDJ 的 N")
    kdj.add_argument("--m1", type=int, default=3)
    kdj.add_argument("--m2", type=int, default=3)
    similar = studies.add_parser("similar-day", help="窄幅日或冲高回落的次日收益")
    _add_common(similar)
    similar.add_argument("--rule", required=True, choices=["pm05", "rally_fade"])
    similar.add_argument("--band", type=float, default=0.005, help="pm05 带宽，0.005 表示 ±0.5%")
    similar.add_argument("--anchor-date", default="", help="pm05 锚定日；给出后按与该日收益率的距离筛选")
    similar.add_argument("--rally-min", type=float, default=0.03, help="冲高：最高较前收的最小涨幅")
    similar.add_argument("--close-max", type=float, default=0.01, help="回落：收盘较前收的最大涨幅")
    similar.add_argument("--fade-pos", type=float, default=0.5, help="收盘在日内区间的回落位置")
    screen = studies.add_parser(
        "j-screen",
        help="截面：各标的最新可成交 K 线的 J 低于阈值（不是 J 下穿 0 的持有期）",
    )
    screen.add_argument("--dataset-id", type=int, required=True)
    screen.add_argument("--threshold", type=float, default=13.0, help="保留 J 严格小于该值的证券，默认 13")
    screen.add_argument("--n", type=int, default=9, help="KDJ 的 N")
    screen.add_argument("--m1", type=int, default=3)
    screen.add_argument("--m2", type=int, default=3)
    screen.add_argument("--include-st", action="store_true", help="名单保留当前 is_st=1 的证券；默认剔除")
    screen.add_argument("--include-bj", action="store_true", help="名单保留北交所；默认按 .BJ 或 exchange 剔除")
    screen.add_argument("--include-etf", action="store_true", help="名单保留 ETF；默认剔除")
    screen.add_argument("--out", default="", help="输出目录，默认 runs/research/j_screen_j_lt_<阈值>")
    cross = studies.add_parser(
        "cross-check",
        help="用可选 tdxdata 核对最近日线（尤其最新收盘）；不写库",
    )
    cross.add_argument("--symbol", required=True, help="如 688286.SH；不带后缀时按代码前缀补交易所")
    cross.add_argument("--dataset-id", type=int, default=0, help="与本地库对照；0 表示不用库")
    cross.add_argument("--bars", type=int, default=10, help="向通达信要最近多少根日线")
    cross.add_argument("--timeout", type=float, default=30, help="通达信连接加取数的秒数上限")
    cross.add_argument("--akshare", action="store_true", help="再用 akshare 日线（新浪→腾讯→东财）对照同一窗口")
    cross.add_argument("--price-tol", type=float, default=0.02, help="开高低收绝对误差，默认 0.02 元")


def run_research_command(args: argparse.Namespace) -> None:
    if args.study == "cross-check":
        run_cross_check_command(args)
        return
    store = DataStore(store_dir())
    try:
        try:
            dataset = store.load(int(args.dataset_id))
        except KeyError as exc:
            raise SystemExit(str(exc)) from exc
        if args.study == "j-screen":
            try:
                report, frames = run_j_screen(
                    dataset,
                    threshold=float(args.threshold),
                    n=int(args.n),
                    m1=int(args.m1),
                    m2=int(args.m2),
                    exclude_st=not bool(args.include_st),
                    exclude_bj=not bool(args.include_bj),
                    exclude_etf=not bool(args.include_etf),
                )
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            tag = f"j_lt_{report['parameters']['threshold']:g}"
            symbol = "截面"
        elif args.study == "kdj":
            symbol = to_exchange_symbol(args.symbol)
            report, frames = run_kdj(
                dataset,
                symbol,
                hold_days=int(args.hold_days),
                n=int(args.n),
                m1=int(args.m1),
                m2=int(args.m2),
            )
            tag = "j_lt0"
        elif args.study == "similar-day":
            symbol = to_exchange_symbol(args.symbol)
            anchor = as_date(args.anchor_date) if str(args.anchor_date or "").strip() else None
            try:
                report, frames = run_similar_day(
                    dataset,
                    symbol,
                    args.rule,
                    band=float(args.band),
                    anchor_date=anchor,
                    rally_min=float(args.rally_min),
                    close_max=float(args.close_max),
                    fade_pos=float(args.fade_pos),
                )
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            tag = str(args.rule)
        else:
            raise SystemExit(f"未知研究 {args.study}")
        out = Path(args.out).expanduser() if str(args.out or "").strip() else _default_out(report["study"], symbol, tag)
        if not out.is_absolute():
            out = Path.cwd() / out
        write_study(out, report, frames)
        payload = {
            "out": str(out),
            "study": report["study"],
            "symbol": report["symbol"],
            "rule": report["rule"],
            "n": report["n"],
            "fees_slippage": report["fees_slippage"],
            "adjustment": report["adjustment"],
            "disclaimer": report["disclaimer"],
        }
        if report.get("study") == "j_screen":
            payload["threshold"] = report["parameters"]["threshold"]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        store.close()


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--symbol", required=True, help="如 301191.SZ；不带后缀时按代码前缀补交易所")
    parser.add_argument("--out", default="", help="输出目录，默认 runs/research/<研究>_<代码>_<规则>")


def _default_out(study: str, symbol: str, tag: str) -> Path:
    if not symbol or symbol == "截面":
        return runs_dir() / "research" / f"{study}_{tag}"
    safe = symbol.replace(".", "")
    return runs_dir() / "research" / f"{study}_{safe}_{tag}"


def _require_trade(dataset: Dataset, symbol: str) -> pd.DataFrame:
    trade = tradable_bars(dataset.bars, symbol)
    if trade.empty:
        raise SystemExit(f"数据集 {dataset.id} 中没有 {symbol} 的可成交 K 线（停牌或无量已排除）")
    return trade


def _adjustment(dataset: Dataset, symbol: str) -> str:
    frame = dataset.bars[dataset.bars["symbol"].astype(str) == symbol]
    factor = frame["adj_factor"] if "adj_factor" in frame.columns else None
    return adjustment_text(dataset.source, factor)
