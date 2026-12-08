"""P0：入库默认 ETF/成分防护与 already_covered / manifest 回归。"""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd

from ashare_quant.cli import _resolve_symbols, build_parser, main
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
