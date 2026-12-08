"""KDJ 与相似日：口径、未复权价格，以及报告里的强制披露。"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ashare_quant.cli import build_parser, main
from ashare_quant.data.store import DataStore, Dataset
from ashare_quant.research.disclosures import DISCLAIMER, FEES_SLIPPAGE
from ashare_quant.research.kdj import j_cross_below_zero, kdj_tdx
from ashare_quant.research.service import run_kdj, run_similar_day
from ashare_quant.research.similar import screen_pm05, screen_rally_fade
from ashare_quant.sample_data import build_fixture_bundle


def _dataset(bars: pd.DataFrame, source: str = "akshare") -> Dataset:
    return Dataset(
        id=7,
        name="synthetic",
        source=source,
        content_hash="hash-synthetic",
        bars=bars,
        symbols=pd.DataFrame({"symbol": sorted(bars["symbol"].astype(str).unique())}),
        calendar=[],
        constituents=pd.DataFrame(),
        fundamentals=pd.DataFrame(),
    )


def _bars(rows: list[dict], symbol: str = "000001.SZ", adj: float | list[float] = 1.0) -> pd.DataFrame:
    records = []
    for index, row in enumerate(rows):
        factor = adj[index] if isinstance(adj, list) else adj
        records.append(
            {
                "date": row["date"],
                "symbol": symbol,
                "open": row.get("open", row["close"]),
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
                "volume": row.get("volume", 1_000),
                "amount": row.get("amount", 10_000),
                "adj_factor": factor,
                "limit_up": None,
                "limit_down": None,
                "is_suspended": row.get("is_suspended", False),
                "split_ratio": 1.0,
            }
        )
    return pd.DataFrame(records)


def _assert_disclosures(report: dict, markdown: str, *, source: str) -> None:
    assert report["n"] == report["sample_size"]
    assert isinstance(report["n"], int)
    assert report["fees_modeled"] is False
    assert report["slippage_modeled"] is False
    assert report["fees_slippage"] == FEES_SLIPPAGE
    assert "未计入费用与滑点" in report["fees_slippage"]
    assert report["disclaimer"] == DISCLAIMER
    assert "不构成投资建议" in report["disclaimer"]
    assert "样本数 n =" in markdown
    assert f"样本数 n = {report['n']}" in markdown
    assert "未计入费用与滑点" in markdown
    assert "复权口径：" in markdown
    assert "不构成投资建议" in markdown
    assert report["adjustment"]
    if source == "akshare":
        assert report["adjustment"].startswith("未复权 OHLC（AKShare")
    else:
        assert f"来源为 {source}" in report["adjustment"]
        assert "不把其他来源说成 AKShare 未复权" in report["adjustment"]
    assert "adj_factor" in report["adjustment"]
    assert "复权口径：" + report["adjustment"] in markdown


def test_kdj_cross_and_hold_uses_raw_open_close():
    start = date(2024, 1, 2)
    rows = []
    highs = [10, 10, 10, 10, 10, 10]
    lows = [10, 10, 8, 8, 8, 8]
    closes = [10, 10, 8, 8, 8, 8]
    opens = [10, 10, 9, 8, 8.5, 8]
    for offset, (high, low, close, open_) in enumerate(zip(highs, lows, closes, opens)):
        rows.append(
            {
                "date": start + timedelta(days=offset),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    bars = _bars(rows, adj=5.0)
    rsv, k, d, j = kdj_tdx(bars["high"], bars["low"], bars["close"], n=3, m1=3, m2=3)
    assert np.isnan(j[0]) and np.isnan(j[1])
    np.testing.assert_allclose(j[2], 11.1111111111, rtol=0, atol=1e-9)
    np.testing.assert_allclose(j[3], -7.4074074074, rtol=0, atol=1e-9)
    assert j_cross_below_zero(j) == [3]

    dataset = _dataset(bars, source="akshare")
    report, frames = run_kdj(dataset, "000001", hold_days=2, n=3, m1=3, m2=3)
    trades = frames["trades_primary_cross_2d_close.csv"]
    assert list(trades["signal_date"]) == ["2024-01-05"]
    assert list(trades["buy_date"]) == ["2024-01-06"]
    assert list(trades["sell_date"]) == ["2024-01-07"]
    assert float(trades.iloc[0]["buy_open"]) == 8.5
    assert float(trades.iloc[0]["sell_price"]) == 8.0
    assert float(trades.iloc[0]["ret"]) == 8.0 / 8.5 - 1.0
    assert float(frames["kdj_series.csv"].iloc[0]["close"]) == 10.0
    assert report["n"] == 1
    assert report["primary"]["stats"]["n"] == 1
    assert report["primary"]["stats"]["win"] == 0
    assert report["primary"]["stats"]["loss"] == 1
    assert "并非全程为 1" in report["adjustment"]
    from ashare_quant.research.disclosures import render_report_md

    _assert_disclosures(report, render_report_md(report), source="akshare")


def test_kdj_empty_sample_still_discloses():
    rows = [
        {"date": date(2024, 1, 2), "high": 10, "low": 10, "close": 10},
        {"date": date(2024, 1, 3), "high": 10, "low": 10, "close": 10},
        {"date": date(2024, 1, 4), "high": 10, "low": 10, "close": 10},
    ]
    dataset = _dataset(_bars(rows), source="fixture")
    report, frames = run_kdj(dataset, "000001.SZ", hold_days=5, n=9)
    assert report["n"] == 0
    assert report["primary"]["stats"]["win_rate_pct"] is None
    assert frames["trades_primary_cross_5d_close.csv"].empty
    from ashare_quant.research.disclosures import render_report_md

    markdown = render_report_md(report)
    _assert_disclosures(report, markdown, source="fixture")
    assert "n = 0" in markdown


def test_pm05_band_and_anchor_ignore_adj_factor():
    rows = [
        {"date": date(2024, 2, 1), "high": 10, "low": 10, "close": 10},
        {"date": date(2024, 2, 2), "high": 10.2, "low": 10, "close": 10.04},
        {"date": date(2024, 2, 5), "high": 11, "low": 10, "close": 11},
        {"date": date(2024, 2, 6), "high": 11, "low": 10.9, "close": 11},
    ]
    # 原始日收益 0.004 落在 ±0.5% 内；若误乘 adj_factor=2，收益会远大于带宽。
    bars = _bars(rows, adj=[1.0, 2.0, 2.0, 2.0])
    pairs, meta = screen_pm05(bars, band=0.005)
    assert meta["anchor_date"] is None
    assert list(pairs["date"]) == ["2024-02-02"]
    assert float(pairs.iloc[0]["next_ret"]) == 11 / 10.04 - 1.0

    anchored, meta_a = screen_pm05(bars, band=0.005, anchor_date=date(2024, 2, 2))
    assert meta_a["anchor_excluded"] is True
    assert "2024-02-02" not in set(anchored["date"])

    dataset = _dataset(bars, source="akshare")
    report, frames = run_similar_day(dataset, "000001.SZ", "pm05", band=0.005)
    assert report["n"] == 1
    assert report["primary_pm05"]["next_day_stats"]["n"] == 1
    assert report["primary"]["stats"]["n"] == 1
    assert "similar_primary_pm05.csv" in frames
    from ashare_quant.research.disclosures import render_report_md

    _assert_disclosures(report, render_report_md(report), source="akshare")


def test_rally_fade_boundaries():
    rows = [
        {"date": date(2024, 3, 1), "open": 100, "high": 100, "low": 100, "close": 100},
        {"date": date(2024, 3, 4), "open": 101, "high": 103, "low": 99, "close": 101},
        {"date": date(2024, 3, 5), "open": 100, "high": 101, "low": 99, "close": 100.5},
        {"date": date(2024, 3, 6), "open": 100, "high": 100, "low": 100, "close": 100},
    ]
    pairs, _meta = screen_rally_fade(_bars(rows))
    assert list(pairs["date"]) == ["2024-03-04"]
    assert list(pairs["next_date"]) == ["2024-03-05"]
    assert float(pairs.iloc[0]["next_ret"]) == 100.5 / 101 - 1.0

    dataset = _dataset(_bars(rows), source="fixture")
    report, frames = run_similar_day(dataset, "000001.SZ", "rally_fade")
    assert report["n"] == 1
    assert report["PRIMARY_rally_fade"]["next_day_stats"]["up"] == 0
    assert report["PRIMARY_rally_fade"]["next_day_stats"]["down"] == 1
    assert "similar_primary_rally_fade.csv" in frames
    from ashare_quant.research.disclosures import render_report_md

    _assert_disclosures(report, render_report_md(report), source="fixture")


def test_similar_day_skips_suspended_when_picking_next_session():
    rows = [
        {"date": date(2024, 4, 1), "high": 10, "low": 9, "close": 10},
        {"date": date(2024, 4, 2), "high": 10, "low": 10, "close": 10, "volume": 0, "is_suspended": True},
        {"date": date(2024, 4, 3), "high": 10.2, "low": 9.9, "close": 10.02},
        {"date": date(2024, 4, 4), "high": 10.2, "low": 9.9, "close": 10.02},
    ]
    dataset = _dataset(_bars(rows), source="akshare")
    report, frames = run_similar_day(dataset, "000001.SZ", "pm05")
    pairs = frames["similar_primary_pm05.csv"]
    assert list(pairs["date"]) == ["2024-04-03"]
    assert list(pairs["next_date"]) == ["2024-04-04"]
    assert "2024-04-02" not in set(pairs["date"]) | set(pairs["next_date"])
    assert report["n"] == 1


def test_research_parser_defaults():
    parser = build_parser()
    kdj = parser.parse_args(["research", "kdj", "--dataset-id", "5", "--symbol", "301191.SZ"])
    assert kdj.study == "kdj"
    assert kdj.hold_days == 5
    assert kdj.n == 9
    similar = parser.parse_args(
        ["research", "similar-day", "--dataset-id", "4", "--symbol", "603226.SH", "--rule", "pm05"]
    )
    assert similar.rule == "pm05"
    assert similar.band == 0.005
    assert similar.rally_min == 0.03


def test_cli_research_writes_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    bundle = build_fixture_bundle()
    store = DataStore(tmp_path / "data" / "store")
    dataset = store.ingest(
        name="fixture-research",
        source="fixture",
        bars=bundle["bars"],
        symbols=bundle["symbols"],
        calendar=[date.fromisoformat(item) for item in bundle["calendar"]["trade_date"]],
        constituents=bundle["constituents"],
        fundamentals=bundle["fundamentals"],
    )
    store.close()
    out = tmp_path / "kdj-out"
    main(
        [
            "research",
            "kdj",
            "--dataset-id",
            str(dataset.id),
            "--symbol",
            "000001.SZ",
            "--hold-days",
            "5",
            "--out",
            str(out),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert isinstance(summary["n"], int)
    assert "不构成投资建议" in summary["disclaimer"]
    assert "未计入费用与滑点" in summary["fees_slippage"]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    markdown = (out / "report.md").read_text(encoding="utf-8")
    _assert_disclosures(report, markdown, source="fixture")
    assert (out / "kdj_series.csv").exists()
    assert (out / "trades_primary_cross_5d_close.csv").exists()
    assert "close" in pd.read_csv(out / "kdj_series.csv").columns
