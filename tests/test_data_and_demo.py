from datetime import date

import pandas as pd

from ashare_quant.data.providers import (
    load_fixture_bundle,
    map_constituent_snapshot,
    map_finance_indicators,
    map_ohlcv,
    snapshot_constituents,
    volume_to_shares,
)
from ashare_quant.data.store import DataStore
from ashare_quant.experiment import run_demo
from ashare_quant.gateway import ResearchOnlyGateway
from ashare_quant.qlib_adapter import export_qlib_bundle, to_qlib_instrument
from ashare_quant.sample_data import build_fixture_bundle
from ashare_quant.universe import pit_symbols
from tests.helpers import symbols


def test_volume_unit_and_snapshot_is_not_backfilled():
    lots = pd.Series([100.0])
    amount = pd.Series([100_000.0])
    price = pd.Series([10.0])
    shares, unit = volume_to_shares(lots, amount, price)
    assert unit == "lot"
    assert float(shares.iloc[0]) == 10_000

    already, unit = volume_to_shares(pd.Series([10_000.0]), amount, price)
    assert unit == "share"
    assert float(already.iloc[0]) == 10_000

    raw = pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "开盘": [10],
            "收盘": [10],
            "最高": [10],
            "最低": [10],
            "成交量": [100],
            "成交额": [100_000],
        }
    )
    mapped = map_ohlcv(raw)
    assert float(mapped["volume"].iloc[0]) == 10_000

    snap = snapshot_constituents(["000001.SZ"], "000300.SH", date(2024, 6, 3))
    assert pit_symbols(snap, "000300.SH", date(2024, 6, 2)) == set()
    assert pit_symbols(snap, "000300.SH", date(2024, 6, 3)) == {"000001.SZ"}
    csindex = pd.DataFrame(
        {"日期": ["20240603"], "成分券代码": ["600000"], "交易所": ["上海证券交易所"]}
    )
    parsed = map_constituent_snapshot(csindex, "000300.SH", date(2024, 6, 1))
    assert parsed.iloc[0]["symbol"] == "600000.SH"
    assert pit_symbols(parsed, "000300.SH", date(2024, 5, 1)) == set()


def test_finance_mapper_keeps_notice_date():
    raw = pd.DataFrame(
        {
            "REPORT_DATE": ["2023-12-31"],
            "NOTICE_DATE": ["2024-03-28"],
            "BPS": [12.5],
        }
    )
    mapped = map_finance_indicators(raw, "000001.SZ")
    assert mapped.iloc[0]["bps"] == 12.5
    assert str(mapped.iloc[0]["announce_date"]) == "2024-03-28"


def test_store_roundtrip_and_delisted_name_stays(tmp_path):
    bundle = build_fixture_bundle()
    store = DataStore(tmp_path / "store")
    dataset = store.ingest(
        name="fixture-v1",
        source="fixture",
        bars=bundle["bars"],
        symbols=bundle["symbols"],
        calendar=[date.fromisoformat(item) for item in bundle["calendar"]["trade_date"]],
        constituents=bundle["constituents"],
        fundamentals=bundle["fundamentals"],
        content_hash="test-hash",
    )
    again = store.ingest(
        name="fixture-v1",
        source="fixture",
        bars=bundle["bars"],
        symbols=bundle["symbols"],
        calendar=dataset.calendar,
        constituents=bundle["constituents"],
        fundamentals=bundle["fundamentals"],
        content_hash="test-hash",
    )
    assert again.id == dataset.id
    assert "000003.SZ" in set(dataset.symbols["symbol"])
    events = bundle["events"]
    assert events["pit_add_symbol"] not in pit_symbols(
        dataset.constituents, "000300.SH", date(2023, 3, 1)
    )
    assert events["pit_add_symbol"] in pit_symbols(
        dataset.constituents, "000300.SH", events["pit_add_date"]
    )
    assert events["delist_symbol"] in set(dataset.symbols["symbol"])
    assert len(dataset.bars) == len(bundle["bars"])
    partitioned = list((tmp_path / "store" / "bars").glob("dataset_id=*/year=*/bars.parquet"))
    assert partitioned
    assert events["pit_remove_symbol"] not in pit_symbols(
        dataset.constituents, "000300.SH", events["pit_remove_date"]
    )
    store.close()


def test_fixture_bundle_has_the_special_cases():
    bundle = build_fixture_bundle()
    events = bundle["events"]
    bars = bundle["bars"]
    up = bars[(bars["symbol"] == events["limit_up_symbol"]) & (bars["date"] == events["limit_up_date"].isoformat())]
    assert float(up["open"].iloc[0]) == float(up["high"].iloc[0]) == float(up["low"].iloc[0]) == float(up["limit_up"].iloc[0])
    assert float(up["volume"].iloc[0]) > 0
    down = bars[(bars["symbol"] == events["limit_down_symbol"]) & (bars["date"] == events["limit_down_date"].isoformat())]
    assert float(down["low"].iloc[0]) == float(down["limit_down"].iloc[0])
    halted = bars[(bars["symbol"] == events["suspend_symbol"]) & (bars["date"] == events["suspend_dates"][0].isoformat())]
    assert int(halted["is_suspended"].iloc[0]) == 1
    assert float(halted["volume"].iloc[0]) == 0
    assert events["delist_symbol"] in set(bundle["symbols"]["symbol"])


def test_gateway_refuses_orders():
    try:
        ResearchOnlyGateway().submit_order({"symbol": "000001.SZ"})
    except NotImplementedError as exc:
        assert "不连接券商" in str(exc)
    else:
        raise AssertionError("网关不应该接受报单")


def test_qlib_export_layout(tmp_path):
    bundle = build_fixture_bundle()
    dest = export_qlib_bundle(
        bundle["bars"],
        bundle["symbols"],
        [date.fromisoformat(item) for item in bundle["calendar"]["trade_date"] if item >= "2023-03-01"],
        tmp_path / "qlib",
    )
    calendar = (dest / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    assert calendar[0] >= "2023-03-01"
    instruments = (dest / "instruments" / "all.txt").read_text(encoding="utf-8")
    assert to_qlib_instrument("000001.SZ") in instruments
    blob = (dest / "features" / "sz000001" / "close.day.bin").read_bytes()
    assert len(blob) >= 4


def test_demo_writes_chinese_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    # 夹具仍从仓库读取；运行目录改到临时目录，避免污染工作区。
    monkeypatch.delenv("ASHARE_QUANT_HOME", raising=False)
    outcome = run_demo(store_root=tmp_path / "store", run_root=tmp_path / "runs")
    report = (outcome["run_dir"] / "report.md").read_text(encoding="utf-8")
    assert "不构成投资建议" in report
    assert outcome["metrics"]["n_fills"] > 0
    assert outcome["meta"]["seed"] == 7
    assert outcome["meta"]["dataset_hash"]
    assert "最大回撤" in report
    loaded = load_fixture_bundle()
    assert "000001.SZ" in set(loaded.symbols["symbol"])
    assert not symbols({"symbol": "000001.SZ"}).empty
