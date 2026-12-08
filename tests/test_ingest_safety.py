"""P0：入库默认 ETF/成分防护与 already_covered / manifest 回归。"""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd

from ashare_quant.cli import _resolve_symbols, build_parser, main, resolve_ingest_index_code
from ashare_quant.data.providers import AkshareProvider, FixtureBundle
from ashare_quant.data.store import DataStore
from ashare_quant.sample_data import build_fixture_bundle


class _DummyProvider:
    """symbols-only 路径不应触发 universe 网络调用。"""

    client = None


def test_ingest_parser_etfs_and_index_default_empty():
    parser = build_parser()
    args = parser.parse_args(["ingest", "--source", "akshare", "--symbols", "301191.SZ"])
    assert args.etfs == ""
    assert args.index_code == ""
    assert args.append_dataset_id == 0
    assert args.as_new_dataset is False
    assert args.workers == 1
    assert args.sina_qps is None
    assert args.tx_qps is None
    assert args.em_qps is None


def test_resolve_symbols_symbols_only_no_silent_etfs():
    args = SimpleNamespace(symbols="301191.SZ", universe="", etfs="")
    out = _resolve_symbols(args, _DummyProvider())
    assert out == ["301191.SZ"]


def test_resolve_symbols_explicit_etfs_still_appended():
    args = SimpleNamespace(symbols="301191.SZ", universe="", etfs="510300.SH,510500.SH")
    out = _resolve_symbols(args, _DummyProvider())
    assert out == ["301191.SZ", "510300.SH", "510500.SH"]


def _single_symbol_bundle(symbol: str = "000001.SZ"):
    bundle = build_fixture_bundle()
    bars = bundle["bars"]
    bars = bars[bars["symbol"].astype(str) == symbol].copy()
    assert not bars.empty, f"fixture 缺少 {symbol}"
    symbols = bundle["symbols"]
    symbols = symbols[symbols["symbol"].astype(str) == symbol].copy()
    constituents = pd.DataFrame(columns=["index_code", "symbol", "in_date", "out_date"])
    fundamentals = bundle["fundamentals"]
    if fundamentals is not None and not fundamentals.empty and "symbol" in fundamentals.columns:
        fundamentals = fundamentals[fundamentals["symbol"].astype(str) == symbol].copy()
    else:
        fundamentals = pd.DataFrame()
    calendar = [date.fromisoformat(item) for item in bundle["calendar"]["trade_date"]]
    return {
        "bars": bars,
        "symbols": symbols,
        "constituents": constituents,
        "fundamentals": fundamentals,
        "calendar": calendar,
    }


def test_store_manifest_written_on_ingest_and_extend(tmp_path):
    data = _single_symbol_bundle()
    store = DataStore(tmp_path / "store")
    dataset = store.ingest(
        name="single-000001",
        source="fixture",
        bars=data["bars"],
        symbols=data["symbols"],
        calendar=data["calendar"],
        constituents=data["constituents"],
        fundamentals=data["fundamentals"],
    )
    root_manifest = tmp_path / "store" / "manifests.json"
    per = tmp_path / "store" / "manifests" / f"dataset_{dataset.id}.json"
    assert root_manifest.exists()
    assert per.exists()
    payload = json.loads(root_manifest.read_text(encoding="utf-8"))
    assert payload["datasets"][0]["symbols"] == ["000001.SZ"]
    assert payload["datasets"][0]["n_bars"] == len(data["bars"])
    assert payload["datasets"][0]["content_hash"] == dataset.content_hash

    before_hash = dataset.content_hash
    # 重复 bars 增量：行数不变，但 content_hash 可能因 note/合并路径变化——这里只确认 manifest 刷新且无新证券
    extended = store.extend(dataset.id, bars=data["bars"].iloc[:5].copy(), note="audit-extend")
    assert set(extended.symbols["symbol"].astype(str)) == {"000001.SZ"}
    refreshed = json.loads(root_manifest.read_text(encoding="utf-8"))
    assert refreshed["datasets"][0]["n_symbols"] == 1
    assert refreshed["datasets"][0]["symbols"] == ["000001.SZ"]
    # 完全相同 bars 去重后 hash 应保持（无新内容）
    assert extended.content_hash == before_hash
    store.close()


def test_cli_append_already_covered_preserves_hash(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    data = _single_symbol_bundle("000001.SZ")
    store = DataStore(tmp_path / "data" / "store")
    dataset = store.ingest(
        name="single-covered",
        source="akshare",
        bars=data["bars"],
        symbols=data["symbols"],
        calendar=data["calendar"],
        constituents=data["constituents"],
        fundamentals=data["fundamentals"],
        content_hash="covered-hash-v1",
    )
    cov = store.coverage(dataset.id)
    before_hash = dataset.content_hash
    before_symbols = set(dataset.symbols["symbol"].astype(str))
    n_bars = cov["n_bars"]
    store.close()

    main(
        [
            "ingest",
            "--source",
            "akshare",
            "--symbols",
            "000001.SZ",
            "--start",
            cov["start"],
            "--end",
            cov["end"],
            "--append-dataset-id",
            str(dataset.id),
        ]
    )
    out = capsys.readouterr().out
    assert "already_covered" in out

    store2 = DataStore(tmp_path / "data" / "store")
    again = store2.load(dataset.id)
    cov2 = store2.coverage(dataset.id)
    assert again.content_hash == before_hash
    assert set(again.symbols["symbol"].astype(str)) == before_symbols
    assert cov2["n_bars"] == n_bars
    assert cov2["n_symbols"] == 1
    store2.close()


def test_cli_symbols_only_would_not_expand_with_default_etfs(tmp_path, monkeypatch, capsys):
    """回归：若默认仍带 ETF，already_covered 会被破坏并扩容；默认空后应 already_covered。"""
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    data = _single_symbol_bundle("000001.SZ")
    store = DataStore(tmp_path / "data" / "store")
    dataset = store.ingest(
        name="single-no-etf",
        source="akshare",
        bars=data["bars"],
        symbols=data["symbols"],
        calendar=data["calendar"],
        constituents=data["constituents"],
        fundamentals=data["fundamentals"],
        content_hash="no-etf-hash",
    )
    cov = store.coverage(dataset.id)
    store.close()

    # 显式传空 etfs（与 CLI 默认一致）
    parser = build_parser()
    args = parser.parse_args(
        [
            "ingest",
            "--source",
            "akshare",
            "--symbols",
            "000001.SZ",
            "--start",
            cov["start"],
            "--end",
            cov["end"],
            "--append-dataset-id",
            str(dataset.id),
        ]
    )
    assert args.etfs == ""
    resolved = _resolve_symbols(args, _DummyProvider())
    assert resolved == ["000001.SZ"]

    main(
        [
            "ingest",
            "--source",
            "akshare",
            "--symbols",
            "000001.SZ",
            "--start",
            cov["start"],
            "--end",
            cov["end"],
            "--append-dataset-id",
            str(dataset.id),
        ]
    )
    assert "already_covered" in capsys.readouterr().out

    store2 = DataStore(tmp_path / "data" / "store")
    again = store2.load(dataset.id)
    assert set(again.symbols["symbol"].astype(str)) == {"000001.SZ"}
    store2.close()


def test_resolve_ingest_index_code_single_symbol_stays_empty():
    assert resolve_ingest_index_code("", "") is None
    assert resolve_ingest_index_code(None, "") is None
    assert resolve_ingest_index_code("   ", None) is None
    assert resolve_ingest_index_code("", "hs300") == "000300.SH"
    assert resolve_ingest_index_code("000905.SH", "") == "000905.SH"
    assert resolve_ingest_index_code(" 000300.SH ", "hs300") == "000300.SH"


class _HistClient:
    """不访问网络。index_constituents 被调用时记下来，默认可以返回一张很小的成分表。"""

    def __init__(self):
        self.constituent_calls: list[str] = []
        self.adjusts: list[str] = []

    def index_constituents(self, index_code: str) -> pd.DataFrame:
        self.constituent_calls.append(index_code)
        return pd.DataFrame({"成分券代码": ["600000"], "交易所": ["上海证券交易所"]})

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
        raise AssertionError("单票行情测试不应拉财务")

    def dividend_splits(self, symbol: str) -> pd.DataFrame:
        raise AssertionError("单票行情测试不应拉公司行为")

    def st_list(self) -> pd.DataFrame:
        """这组测试不覆盖 ST。空表是显式快照，不是把 is_st 写死成 0。"""
        return pd.DataFrame(columns=["代码", "名称"])


def _fetch_one(client: _HistClient, index_code):
    provider = AkshareProvider(client=client)
    return provider.fetch(
        ["000001.SZ"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        index_code=index_code,
        with_fundamentals=False,
        with_splits=False,
        progress=False,
    )


def test_provider_single_symbol_does_not_snapshot_constituents():
    for index_code in (None, "", "   "):
        client = _HistClient()
        bundle = _fetch_one(client, index_code)
        assert client.constituent_calls == []
        assert bundle.constituents.empty
        assert client.adjusts[0] == ""


def test_provider_explicit_index_code_still_snapshots():
    client = _HistClient()
    bundle = _fetch_one(client, "000905.SH")
    assert client.constituent_calls == ["000905.SH"]
    assert set(bundle.constituents["index_code"].astype(str)) == {"000905.SH"}
    assert "600000.SH" in set(bundle.constituents["symbol"].astype(str))


def test_cli_single_symbol_ingest_stores_no_constituents(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    seen: dict = {}
    data = _single_symbol_bundle("000001.SZ")

    class FakeProvider:
        def fetch(self, symbols, start, end, index_code=None, **kwargs):
            seen["index_code"] = index_code
            seen["symbols"] = list(symbols)
            bars = data["bars"].copy()
            bars.attrs["warnings"] = []
            return FixtureBundle(
                bars=bars,
                symbols=data["symbols"],
                calendar=data["calendar"],
                constituents=data["constituents"],
                fundamentals=data["fundamentals"],
            )

    monkeypatch.setattr("ashare_quant.cli.AkshareProvider", lambda: FakeProvider())
    main(
        [
            "ingest",
            "--source",
            "akshare",
            "--symbols",
            "000001.SZ",
            "--start",
            "2024-01-02",
            "--end",
            "2024-01-03",
            "--no-fundamentals",
            "--no-splits",
            "--name",
            "single-no-index",
        ]
    )
    assert seen["index_code"] is None
    assert seen["symbols"] == ["000001.SZ"]
    assert "000300" not in capsys.readouterr().out

    store = DataStore(tmp_path / "data" / "store")
    loaded = store.load(int(store.list_datasets()[-1]["id"]))
    assert loaded.constituents.empty
    assert set(loaded.symbols["symbol"].astype(str)) == {"000001.SZ"}
    store.close()
