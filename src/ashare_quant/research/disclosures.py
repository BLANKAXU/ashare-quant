"""胜率 / 相似日报告必须带上的披露。研究统计，不构成投资建议。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DISCLAIMER = (
    "不构成投资建议。这是历史样本统计，不是未来表现，不能作为买卖依据，也不能用于实盘下单。"
)

FEES_SLIPPAGE = "未计入费用与滑点（佣金、印花税、过户费和滑点都没有建模）。"

EXECUTION = (
    "未模拟成交约束：不检查涨跌停能否成交、停牌、流动性与 T+1。"
    "卖出日晚于买入日时，T+1 在日历上可以满足，但本统计仍不保证这些价格真实可成交。"
    "每条样本独立计数，不合成净值，重叠区间不互相挤占。"
)


def adjustment_text(source: str, adj_factor: pd.Series | None) -> str:
    """复权口径：AKShare 来源写明未复权 OHLC；其他来源只说明库内原值，不冒充 AKShare。"""
    varies = False
    if adj_factor is not None and len(adj_factor):
        values = pd.to_numeric(adj_factor, errors="coerce").fillna(1.0)
        finite = values[np.isfinite(values.to_numpy(dtype=float))]
        if len(finite):
            varies = bool((finite - 1.0).abs().max() > 1e-12)
    factor_note = (
        " 库内 adj_factor 并非全程为 1，本统计仍不乘该因子。"
        if varies
        else " 本统计不乘 adj_factor。"
    )
    if source == "akshare":
        return "未复权 OHLC（AKShare 入库时 adjust 为空的开高低收）。" + factor_note
    return (
        f"库内 OHLC 原值，来源为 {source}；"
        "仅当来源为 akshare 时约定为 AKShare 未复权价，此处不把其他来源说成 AKShare 未复权。"
        + factor_note
    )


def sign_counts(values: list[float]) -> dict:
    """上涨 / 下跌 / 持平。n 是计入胜率的样本数；空样本的比率留空而不是 0。"""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "up": 0,
            "down": 0,
            "flat": 0,
            "win": 0,
            "loss": 0,
            "mean": None,
            "median": None,
            "win_rate": None,
            "win_rate_pct": None,
        }
    up = int((arr > 0).sum())
    down = int((arr < 0).sum())
    flat = int((arr == 0).sum())
    win_rate = up / n
    return {
        "n": n,
        "up": up,
        "down": down,
        "flat": flat,
        "win": up,
        "loss": down,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "win_rate": float(win_rate),
        "win_rate_pct": round(float(win_rate) * 100, 2),
    }


def assemble_report(
    *,
    study: str,
    title: str,
    symbol: str,
    dataset_id: int,
    dataset_source: str,
    dataset_name: str,
    dataset_hash: str,
    rule: str,
    rule_text: str,
    parameters: dict,
    n: int,
    adjustment: str,
    primary: dict,
    extra: dict | None = None,
    sample_note: str = "",
    git_commit: str = "",
) -> dict:
    payload = {
        "study": study,
        "title": title,
        "symbol": symbol,
        "dataset_id": int(dataset_id),
        "dataset_source": dataset_source,
        "dataset_name": dataset_name,
        "dataset_hash": dataset_hash,
        "rule": rule,
        "rule_text": rule_text,
        "parameters": parameters,
        "n": int(n),
        "sample_size": int(n),
        "sample_note": sample_note,
        "fees_modeled": False,
        "slippage_modeled": False,
        "fees_slippage": FEES_SLIPPAGE,
        "adjustment": adjustment,
        "execution": EXECUTION,
        "disclaimer": DISCLAIMER,
        "git_commit": git_commit,
        "primary": primary,
    }
    if extra:
        payload.update(extra)
    return payload


def render_report_md(report: dict) -> str:
    """中文报告。披露四项固定出现：样本数、费用与滑点、复权口径、免责声明。"""
    n = int(report["n"])
    note = str(report.get("sample_note") or "").strip()
    sample_line = f"- 样本数 n = {n}"
    if note:
        sample_line += f"（{note}）"
    lines = [
        f"# {report['title']}",
        "",
        "## 免责声明",
        "",
        str(report["disclaimer"]),
        "",
        "## 披露",
        "",
        sample_line,
        f"- 费用与滑点：{report['fees_slippage']}",
        f"- 复权口径：{report['adjustment']}",
        f"- 成交约束：{report['execution']}",
        "",
        "## 规则",
        "",
        str(report["rule_text"]),
        "",
        "## 数据",
        "",
        f"- 数据集 #{report['dataset_id']} {report['dataset_name']}（来源 {report['dataset_source']}）",
        f"- 哈希：{report['dataset_hash']}",
        f"- 代码提交：{report.get('git_commit') or 'unknown'}",
        "",
        "## 结果",
        "",
    ]
    stats = (report.get("primary") or {}).get("stats") or {}
    if n == 0:
        lines.append("没有计入样本的记录。上面的 n = 0 就是样本量，不是省略。")
    else:
        lines.extend(_stats_lines(stats))
    if report.get("study") == "j_screen":
        lines.append("- 这是各标的自己的最后一根可成交 K 线上的 J 水平过滤，不是 J 下穿 0 之后的持有期统计。")
        lines.append("- 各标的使用各自的最后一根可成交 K 线，日期可以不同，还没有对齐到同一个交易日。")
        counts = report.get("screen_counts") or {}
        if counts:
            lines.append(
                "- 扫描 {n_scanned} 只，排除 ETF {etf}、北交所 {bj}、ST {st}、"
                "ST 未知 {n_st_unknown}、J 缺失 {missing}、J 不低于阈值 {above}。".format(
                    n_scanned=counts.get("n_scanned", 0),
                    etf=counts.get("n_excluded_etf", 0),
                    bj=counts.get("n_excluded_bj", 0),
                    st=counts.get("n_excluded_st", 0),
                    n_st_unknown=counts.get("n_st_unknown", 0),
                    missing=counts.get("n_j_missing", 0),
                    above=counts.get("n_j_not_below", 0),
                )
            )
        lines.append(f"- 名单文件：{report.get('list_file') or 'j_below.csv'}")
    lines.append("")
    lines.append("研究工具，非投资建议。")
    lines.append("")
    return "\n".join(lines)


def _stats_lines(stats: dict) -> list[str]:
    lines = []
    if stats.get("win_rate_pct") is not None:
        lines.append(
            "- 胜 {win} / 负 {loss} / 平 {flat}，胜率 {pct}%（分子是收益 > 0 的样本）".format(
                win=stats.get("win"),
                loss=stats.get("loss"),
                flat=stats.get("flat"),
                pct=stats.get("win_rate_pct"),
            )
        )
    elif stats.get("up") is not None:
        lines.append(
            "- 上涨 {up} / 下跌 {down} / 持平 {flat}".format(
                up=stats.get("up"),
                down=stats.get("down"),
                flat=stats.get("flat"),
            )
        )
    mean = stats.get("mean")
    median = stats.get("median")
    if mean is not None and median is not None and _finite(mean) and _finite(median):
        lines.append(f"- 平均收益 {float(mean):.6%}，中位数 {float(median):.6%}")
    return lines


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
