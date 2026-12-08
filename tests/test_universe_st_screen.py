"""策略 b1 所需的平台能力：全部 A 股名单、当前 ST、北交所过滤、J 水平截面。

这些测试不访问网络。ST 与全部 A 股名单都用假的客户端。
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import pytest

from ashare_quant.cli import _resolve_symbols, build_parser, main, resolve_ingest_index_code
from ashare_quant.data.providers import (
    A_SHARE_UNIVERSE_NOTE,
    ST_SNAPSHOT_NOTE,
    AkshareProvider,
    map_a_share_codes,
    map_st_symbols,
    name_implies_st,
    select_screening_universe,
    st_symbols_from_names,
)
from ashare_quant.data.store import DataStore
from ashare_quant.research.j_screen import run_j_screen, screen_j_below
from ashare_quant.research.kdj import attach_kdj
from ashare_quant.universe import beijing_mask, exclude_beijing, is_beijing_symbol
from tests.test_research import _assert_disclosures, _bars, _dataset


def test_universe_notes_document_free_akshare_scope():
    assert "stock_info_a_code_name" in A_SHARE_UNIVERSE_NOTE
    assert "ETF" in A_SHARE_UNIVERSE_NOTE
    assert "退市" in A_SHARE_UNIVERSE_NOTE
    assert "北交所" in A_SHARE_UNIVERSE_NOTE
    assert "简称" in ST_SNAPSHOT_NOTE
    assert "ST" in ST_SNAPSHOT_NOTE
    assert "时点" in ST_SNAPSHOT_NOTE
    assert "涨跌停" in ST_SNAPSHOT_NOTE
    assert "不再请求" in ST_SNAPSHOT_NOTE or "默认不再" in ST_SNAPSHOT_NOTE


def test_is_beijing_by_suffix_or_exchange_field():
    assert is_beijing_symbol("830799.BJ")
    assert is_beijing_symbol("430001.BJ")
    assert is_beijing_symbol("920001")
    assert is_beijing_symbol("830799")
    assert is_beijing_symbol("000009.SZ", exchange="BJ")
    assert is_beijing_symbol("000009.SZ", exchange="BSE")
    assert is_beijing_symbol("000009.SZ", exchange="北京证券交易所")
    assert not is_beijing_symbol("000001.SZ", exchange="SZ")
    assert not is_beijing_symbol("600000.SH")
    assert not is_beijing_symbol("688001.SH")
    assert not is_beijing_symbol("688001")
    assert exclude_beijing(["000001.SZ", "830799.BJ", "600000.SH", "920001.BJ"]) == [
        "000001.SZ",
        "600000.SH",
    ]
    frame = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "830799.BJ", "600000.SH", "000009.SZ"],
            "exchange": ["SZ", "BJ", "SH", "BJ"],
        }
    )
    kept = frame.loc[~beijing_mask(frame["symbol"], frame["exchange"])]
    assert list(kept["symbol"]) == ["000001.SZ", "600000.SH"]


def test_screening_universe_is_listed_stocks_without_etf_or_bj():
    raw = pd.DataFrame(
        {
            "code": ["000001", "600000", "688001", "830799", "920001", "510300", "159915", "000002"],
            "name": ["平安", "浦发", "科创", "北交", "北交92", "300ETF", "创业ETF", "万科"],
        }
    )
    mapped = map_a_share_codes(raw)
    selected = select_screening_universe(mapped, include_bj=False)
    assert set(selected["symbol"]) == {"000001.SZ", "600000.SH", "688001.SH", "000002.SZ"}
    assert "510300.SH" not in set(selected["symbol"])
    assert "159915.SZ" not in set(selected["symbol"])
    with_bj = select_screening_universe(mapped, include_bj=True)
    assert {"830799.BJ", "920001.BJ"} <= set(with_bj["symbol"])
    assert "510300.SH" not in set(with_bj["symbol"])
    assert list(selected.loc[selected["symbol"] == "000001.SZ", "name"]) == ["平安"]


def test_resolve_universe_all_uses_provider_and_keeps_explicit_symbols():
    class _Provider:
        def __init__(self):
            self.kwargs = None

        def list_a_share_universe(self, *, include_bj: bool = False):
            self.kwargs = {"include_bj": include_bj}
            rows = [
                {"symbol": "000001.SZ", "name": "平安银行"},
                {"symbol": "600000.SH", "name": "浦发银行"},
            ]
            if include_bj:
                rows.append({"symbol": "830799.BJ", "name": "北交"})
            return pd.DataFrame(rows)

    provider = _Provider()
    args = type("A", (), {})()
    args.symbols = "301191.SZ"
    args.universe = "all"
    args.etfs = ""
    args.include_bj = False
    args.end = ""
    assert _resolve_symbols(args, provider) == ["301191.SZ", "000001.SZ", "600000.SH"]
    assert provider.kwargs == {"include_bj": False}
    assert resolve_ingest_index_code("", "all") is None

    parser = build_parser()
    parsed = parser.parse_args(["ingest", "--source", "akshare", "--universe", "all"])
    assert parsed.universe == "all"
    assert parsed.include_bj is False
    included = parser.parse_args(
        ["ingest", "--source", "akshare", "--universe", "all", "--include-bj"]
    )
    assert included.include_bj is True


def test_map_st_symbols_from_risk_board_codes():
    raw = pd.DataFrame({"代码": ["000001", "600000", ""], "名称": ["ST平安", "*ST浦发", ""]})
    assert map_st_symbols(raw) == {"000001.SZ", "600000.SH"}


def test_name_implies_st_covers_star_st_and_spares_s_prefix():
    assert name_implies_st("ST海王")
    assert name_implies_st("*ST美丽")
    assert name_implies_st("  *st 皇庭 ")
    assert not name_implies_st("S佳通")
    assert not name_implies_st("平安银行")
    assert not name_implies_st("")
    assert st_symbols_from_names(
        {
            "000078.SZ": "ST海王",
            "000010.SZ": "*ST美丽",
            "600182.SH": "S佳通",
            "000001.SZ": "平安银行",
        }
    ) == {"000078.SZ", "000010.SZ"}


class _BoardClient:
    """两只股票的未复权日线；简称由 name_map 或 a_share_list 提供。"""

    def __init__(self, *, fail_names: bool = False, universe_names: dict[str, str] | None = None):
        self.fail_names = fail_names
        self.universe_names = universe_names or {}
        self.st_calls = 0
        self.a_share_calls = 0
        self.adjusts: list[str] = []

    def st_list(self) -> pd.DataFrame:
        self.st_calls += 1
        raise AssertionError("默认入库路径不应再调用 st_list / stock_zh_a_st_em")

    def a_share_list(self) -> pd.DataFrame:
        self.a_share_calls += 1
        if self.fail_names:
            raise RuntimeError("A股名单超时")
        rows = [
            {"code": symbol.split(".")[0], "name": name}
            for symbol, name in self.universe_names.items()
        ]
        return pd.DataFrame(rows)

    def trade_calendar(self) -> pd.DataFrame:
        return pd.DataFrame({"trade_date": ["2024-01-02", "2024-01-03"]})

    def stock_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        self.adjusts.append(adjust)
        if adjust in {"hfq", "qfq"}:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "日期": ["2024-01-02", "2024-01-03"],
                "开盘": [10.0, 10.2],
                "收盘": [10.1, 10.3],
                "最高": [10.4, 10.5],
                "最低": [9.9, 10.0],
                "成交量": [10000, 11000],
                "成交额": [101000.0, 113300.0],
            }
        )

    def finance(self, symbol: str) -> pd.DataFrame:
        raise AssertionError("ST 测试不应拉财务")

    def dividend_splits(self, symbol: str) -> pd.DataFrame:
        raise AssertionError("ST 测试不应拉公司行为")


def test_fetch_sets_is_st_from_name_heuristic_and_persists(tmp_path):
    client = _BoardClient()
    provider = AkshareProvider(client=client)
    bundle = provider.fetch(
        ["000001.SZ", "000002.SZ", "600182.SH"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        with_fundamentals=False,
        with_splits=False,
        progress=False,
        name_map={"000001.SZ": "*ST平安", "000002.SZ": "万科A", "600182.SH": "S佳通"},
    )
    assert client.st_calls == 0
    assert client.a_share_calls == 0
    flagged = bundle.symbols.set_index("symbol")
    assert int(flagged.loc["000001.SZ", "is_st"]) == 1
    assert int(flagged.loc["000002.SZ", "is_st"]) == 0
    assert int(flagged.loc["600182.SH", "is_st"]) == 0
    assert flagged.loc["000001.SZ", "name"] == "*ST平安"
    assert flagged.loc["000002.SZ", "name"] == "万科A"
    assert flagged.loc["600182.SH", "name"] == "S佳通"
    # 当前 ST 不改写历史涨跌停。主板仍是 10%，不是 ST 的 5%。
    assert float(flagged.loc["000001.SZ", "limit_pct"]) == pytest.approx(0.10)
    assert client.adjusts[0] == ""

    store = DataStore(tmp_path / "store")
    dataset = store.ingest(
        name="st-snapshot",
        source="akshare",
        bars=bundle.bars,
        symbols=bundle.symbols,
        calendar=bundle.calendar,
        constituents=bundle.constituents,
        fundamentals=bundle.fundamentals,
    )
    loaded = store.load(dataset.id)
    stored = loaded.symbols.set_index("symbol")
    assert int(stored.loc["000001.SZ", "is_st"]) == 1
    assert int(stored.loc["000002.SZ", "is_st"]) == 0
    assert int(stored.loc["600182.SH", "is_st"]) == 0
    store.close()


def test_fetch_without_name_map_uses_a_share_list_once():
    client = _BoardClient(
        universe_names={"000001.SZ": "ST样本", "000002.SZ": "普通股"},
    )
    provider = AkshareProvider(client=client)
    bundle = provider.fetch(
        ["000001.SZ", "000002.SZ"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        with_fundamentals=False,
        with_splits=False,
        progress=False,
    )
    assert client.st_calls == 0
    assert client.a_share_calls == 1
    flagged = bundle.symbols.set_index("symbol")
    assert int(flagged.loc["000001.SZ", "is_st"]) == 1
    assert int(flagged.loc["000002.SZ", "is_st"]) == 0


def test_fetch_refuses_to_zero_is_st_when_names_unavailable():
    provider = AkshareProvider(client=_BoardClient(fail_names=True))
    with pytest.raises(RuntimeError, match="is_st"):
        provider.fetch(
            ["000001.SZ"],
            date(2024, 1, 2),
            date(2024, 1, 3),
            with_fundamentals=False,
            with_splits=False,
            progress=False,
        )


def test_screen_j_below_is_strict_and_drops_st_bj_etf():
    day = date(2024, 6, 3)
    cross = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "name": "低", "exchange": "SZ", "asset_type": "stock", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": 12.9},
            {"symbol": "000002.SZ", "name": "界", "exchange": "SZ", "asset_type": "stock", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": 13.0},
            {"symbol": "000004.SZ", "name": "ST", "exchange": "SZ", "asset_type": "stock", "is_st": 1, "date": day, "close": 8, "k": 1, "d": 1, "j": 1.0},
            {"symbol": "000009.SZ", "name": "交易所字段", "exchange": "BJ", "asset_type": "stock", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": 1.0},
            {"symbol": "830799.BJ", "name": "北交", "exchange": "BJ", "asset_type": "stock", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": 1.0},
            {"symbol": "510300.SH", "name": "ETF", "exchange": "SH", "asset_type": "etf", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": 1.0},
            {"symbol": "600000.SH", "name": "缺失", "exchange": "SH", "asset_type": "stock", "is_st": 0, "date": day, "close": 8, "k": 1, "d": 1, "j": float("nan")},
        ]
    )
    hits, counts = screen_j_below(cross, threshold=13)
    assert list(hits["symbol"]) == ["000001.SZ"]
    assert counts["n_pass"] == 1
    assert counts["n_excluded_st"] == 1
    assert counts["n_excluded_bj"] == 2
    assert counts["n_excluded_etf"] == 1
    assert counts["n_j_missing"] == 1
    assert counts["n_j_not_below"] == 1

    with_bj, _ = screen_j_below(cross, threshold=13, exclude_bj=False)
    assert {"000001.SZ", "000009.SZ", "830799.BJ"} <= set(with_bj["symbol"])
    assert "000004.SZ" not in set(with_bj["symbol"])


def _price_block(symbol: str, close: float, *, suspend_last: bool = False) -> pd.DataFrame:
    start = date(2024, 1, 2)
    rows = []
    for offset in range(12):
        last = suspend_last and offset == 11
        rows.append(
            {
                "date": start + timedelta(days=offset),
                "open": close,
                "high": 10.0,
                "low": 8.0,
                "close": close,
                "volume": 0 if last else 1_000,
                "is_suspended": last,
            }
        )
    return _bars(rows, symbol=symbol)


def _assert_j_screen_result_counts(markdown: str, report: dict) -> None:
    """结果段以「- 扫描」开头的排除行列出 screen_counts.n_st_unknown。"""
    counts = report["screen_counts"]
    scan_lines = [line for line in markdown.splitlines() if line.startswith("- 扫描 ")]
    assert scan_lines == [
        "- 扫描 {n_scanned} 只，排除 ETF {etf}、北交所 {bj}、ST {st}、"
        "ST 未知 {n_st_unknown}、J 缺失 {missing}、J 不低于阈值 {above}。".format(
            n_scanned=counts["n_scanned"],
            etf=counts["n_excluded_etf"],
            bj=counts["n_excluded_bj"],
            st=counts["n_excluded_st"],
            n_st_unknown=counts["n_st_unknown"],
            missing=counts["n_j_missing"],
            above=counts["n_j_not_below"],
        )
    ]


def test_j_screen_report_md_lists_nonzero_st_unknown():
    from ashare_quant.research.disclosures import render_report_md

    report = {
        "study": "j_screen",
        "title": "J 截面",
        "disclaimer": "不构成投资建议",
        "n": 1,
        "sample_note": "",
        "fees_slippage": "未计入费用与滑点",
        "adjustment": "来源为 fixture",
        "execution": "无",
        "rule_text": "规则",
        "dataset_id": 1,
        "dataset_name": "fixture",
        "dataset_source": "fixture",
        "dataset_hash": "abc",
        "primary": {"stats": {}},
        "list_file": "j_below.csv",
        "screen_counts": {
            "n_scanned": 21,
            "n_excluded_etf": 1,
            "n_excluded_bj": 2,
            "n_excluded_st": 3,
            "n_st_unknown": 4,
            "n_j_missing": 5,
            "n_j_not_below": 6,
        },
    }
    _assert_j_screen_result_counts(render_report_md(report), report)


def test_j_screen_uses_each_symbols_latest_tradable_j():
    pieces = [
        _price_block("000001.SZ", 8.0),
        _price_block("000002.SZ", 10.0),
        _price_block("000004.SZ", 8.0),
        _price_block("000008.SZ", 8.0, suspend_last=True),
        _price_block("830799.BJ", 8.0),
        _price_block("510300.SH", 8.0),
    ]
    bars = pd.concat(pieces, ignore_index=True)
    symbols = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "name": "低J", "asset_type": "stock", "exchange": "SZ", "is_st": 0},
            {"symbol": "000002.SZ", "name": "高J", "asset_type": "stock", "exchange": "SZ", "is_st": 0},
            {"symbol": "000004.SZ", "name": "ST低J", "asset_type": "stock", "exchange": "SZ", "is_st": 1},
            {"symbol": "000008.SZ", "name": "停牌尾", "asset_type": "stock", "exchange": "SZ", "is_st": 0},
            {"symbol": "830799.BJ", "name": "北交", "asset_type": "stock", "exchange": "BJ", "is_st": 0},
            {"symbol": "510300.SH", "name": "ETF", "asset_type": "etf", "exchange": "SH", "is_st": 0},
        ]
    )
    dataset = _dataset(bars, source="akshare")
    dataset.symbols = symbols
    report, frames = run_j_screen(dataset, threshold=13)
    listed = frames["j_below.csv"]
    assert set(listed["symbol"]) == {"000001.SZ", "000008.SZ"}
    assert "000002.SZ" not in set(listed["symbol"])
    assert "000004.SZ" not in set(listed["symbol"])
    assert "830799.BJ" not in set(listed["symbol"])
    assert "510300.SH" not in set(listed["symbol"])

    low = bars[(bars["symbol"] == "000001.SZ")]
    expected = float(attach_kdj(low)["j"].iloc[-1])
    got = float(listed.set_index("symbol").loc["000001.SZ", "j"])
    assert got == pytest.approx(expected)
    assert got < 13
    assert listed.set_index("symbol").loc["000001.SZ", "date"] == "2024-01-13"
    # 最后一根停牌无量，不用它的 J；日期停在前一根可成交 K 线。
    assert listed.set_index("symbol").loc["000008.SZ", "date"] == "2024-01-12"

    assert report["study"] == "j_screen"
    assert report["n"] == 2
    assert report["parameters"]["threshold"] == 13
    assert report["parameters"]["n"] == 9
    assert report["parameters"]["m1"] == 3
    assert report["parameters"]["m2"] == 3
    assert report["asof"] == "per_symbol_latest_tradable_bar"
    assert "下穿" in report["rule_text"]
    assert "不是" in report["rule_text"]
    from ashare_quant.research.disclosures import render_report_md

    markdown = render_report_md(report)
    _assert_disclosures(report, markdown, source="akshare")
    assert "不构成投资建议" in markdown
    assert "未计入费用与滑点" in markdown
    assert "各自" in markdown or "自己的最后" in report["rule_text"]
    _assert_j_screen_result_counts(markdown, report)


def test_cli_j_screen_writes_list_and_disclosures(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    bars = pd.concat(
        [_price_block("000001.SZ", 8.0), _price_block("000002.SZ", 10.0), _price_block("830799.BJ", 8.0)],
        ignore_index=True,
    )
    symbols = pd.DataFrame(
        [
            {"symbol": "000001.SZ", "name": "低J", "asset_type": "stock", "exchange": "SZ", "list_date": "2020-01-01", "delist_date": "", "lot_size": 100, "limit_pct": 0.1, "is_st": 0},
            {"symbol": "000002.SZ", "name": "高J", "asset_type": "stock", "exchange": "SZ", "list_date": "2020-01-01", "delist_date": "", "lot_size": 100, "limit_pct": 0.1, "is_st": 0},
            {"symbol": "830799.BJ", "name": "北交", "asset_type": "stock", "exchange": "BJ", "list_date": "2020-01-01", "delist_date": "", "lot_size": 100, "limit_pct": 0.3, "is_st": 0},
        ]
    )
    store = DataStore(tmp_path / "data" / "store")
    dataset = store.ingest(
        name="j-screen-fixture",
        source="fixture",
        bars=bars,
        symbols=symbols,
        calendar=sorted(bars["date"].unique()),
        constituents=pd.DataFrame(columns=["index_code", "symbol", "in_date", "out_date"]),
        fundamentals=pd.DataFrame(),
    )
    store.close()
    out = tmp_path / "j-out"
    main(
        [
            "research",
            "j-screen",
            "--dataset-id",
            str(dataset.id),
            "--out",
            str(out),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["n"] == 1
    assert summary["threshold"] == 13
    assert "不构成投资建议" in summary["disclaimer"]
    assert "未计入费用与滑点" in summary["fees_slippage"]
    listed = pd.read_csv(out / "j_below.csv")
    assert list(listed["symbol"]) == ["000001.SZ"]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    markdown = (out / "report.md").read_text(encoding="utf-8")
    _assert_disclosures(report, markdown, source="fixture")
    assert report["study"] == "j_screen"
    assert "下穿" in markdown
    _assert_j_screen_result_counts(markdown, report)

    parser = build_parser()
    args = parser.parse_args(["research", "j-screen", "--dataset-id", "3"])
    assert args.threshold == 13
    assert args.n == 9
    assert args.m1 == 3
    assert args.m2 == 3
    assert args.include_st is False
    assert args.include_bj is False
