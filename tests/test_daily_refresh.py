"""日更只补 asof / 缺口，checkpoint 覆盖占位，审计字段在。网络全部 mock。"""

from __future__ import annotations

import json
import struct
import threading
from datetime import date

import pandas as pd
import pytest

from ashare_quant.cli import (
    build_parser,
    main,
    resolve_daily_refresh_request,
    resolve_daily_refresh_workers,
)
from ashare_quant.data.daily_refresh import (
    cross_check_asof,
    plan_fetch_window,
    run_daily_refresh,
    select_sample,
)
from ashare_quant.data.providers import AkshareProvider
from ashare_quant.data.store import DataStore
from ashare_quant.data.vipdoc import read_vipdoc_daily
from ashare_quant.models import BAR_COLUMNS, limit_price


@pytest.fixture(autouse=True)
def _no_vipdoc_env(monkeypatch):
    monkeypatch.delenv("ASHARE_TDX_VIPDOC", raising=False)


def _symbols(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "name": symbol,
                "asset_type": "stock",
                "exchange": symbol.split(".")[-1],
                "list_date": list_date,
                "delist_date": "",
                "lot_size": 100,
                "limit_pct": 0.10,
                "is_st": 0,
            }
            for symbol, list_date in rows
        ]
    )


def _bar(day: date, symbol: str, close: float, volume: float, *, flat: bool = False) -> dict:
    if flat or volume == 0:
        open_ = high = low = close
    else:
        open_, high, low = close - 0.2, close + 0.2, close - 0.3
    return {
        "date": day,
        "symbol": symbol,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "amount": 0.0 if volume == 0 else volume * close,
        "adj_factor": 1.5,
        "limit_up": close,
        "limit_down": close,
        "is_suspended": volume == 0,
        "split_ratio": 1.0,
    }


def _seed(tmp_path, bars: list[dict], symbols: pd.DataFrame, *, note: str = "keep-me") -> tuple[DataStore, int]:
    store = DataStore(tmp_path / "store")
    frame = pd.DataFrame(bars, columns=BAR_COLUMNS)
    days = sorted({row["date"] for row in bars})
    dataset = store.ingest(
        name="daily-base",
        source="akshare",
        bars=frame,
        symbols=symbols,
        calendar=days,
        constituents=pd.DataFrame(columns=["index_code", "symbol", "in_date", "out_date"]),
        fundamentals=pd.DataFrame(),
        note=note,
    )
    return store, dataset.id


def _ohlc(day: date, close: float, volume: float, *, extra: dict | None = None) -> pd.DataFrame:
    rows = [
        {
            "date": day,
            "open": close - 0.1,
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        }
    ]
    if extra:
        rows.insert(0, extra)
    return pd.DataFrame(rows)


def _close_on(store: DataStore, dataset_id: int, symbol: str, day: date) -> float:
    bars = store.load(dataset_id).bars
    hit = bars[(bars["symbol"].astype(str) == symbol) & (bars["date"].map(lambda value: value) == day)]
    # normalize 之后 date 已是 date；上面的比较在 Timestamp 时会空，下面再滤一次。
    if hit.empty:
        hit = bars[bars["symbol"].astype(str) == symbol]
        hit = hit[hit["date"].map(lambda value: value.isoformat()[:10]) == day.isoformat()]
    assert len(hit) == 1
    return float(hit.iloc[0]["close"]), float(hit.iloc[0]["volume"]), hit.iloc[0]


def test_plan_window_is_asof_when_range_already_covered(tmp_path):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(history, "000001.SZ", 10, 1000), _bar(asof, "000001.SZ", 10, 0, flat=True)],
        _symbols([("000001.SZ", "2020-01-01")]),
    )
    start, end, missing = plan_fetch_window(store, dataset_id, asof)
    assert (start, end) == (asof, asof)
    assert missing == (None, None)
    assert start != history
    store.close()


def test_plan_window_tail_starts_after_coverage_not_at_history(tmp_path):
    history = date(2024, 1, 2)
    covered = date(2024, 6, 3)
    asof = date(2024, 6, 5)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(history, "000001.SZ", 10, 1000), _bar(covered, "000001.SZ", 10.5, 1000)],
        _symbols([("000001.SZ", "2020-01-01")]),
    )
    start, end, _missing = plan_fetch_window(store, dataset_id, asof)
    assert start == date(2024, 6, 4)
    assert end == asof
    assert start > history
    store.close()


def test_refresh_replaces_placeholder_and_does_not_rewrite_history(tmp_path, capsys):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [
            _bar(history, "000001.SZ", 10, 1000),
            _bar(asof, "000001.SZ", 10, 0, flat=True),
            _bar(history, "000002.SZ", 20, 1000),
            _bar(asof, "000002.SZ", 20, 800),
        ],
        _symbols([("000001.SZ", "2020-01-01"), ("000002.SZ", "2020-01-01")]),
    )
    before = store.load(dataset_id).content_hash
    calls: list[tuple[str, date, date]] = []

    def fetch(symbol, start, end):
        calls.append((symbol, start, end))
        assert start == asof and end == asof
        return _ohlc(
            asof,
            11.5,
            3000,
            extra={
                "date": history,
                "open": 1,
                "high": 1,
                "low": 1,
                "close": 1,
                "volume": 9,
                "amount": 9,
            },
        )

    def reference(symbol, day):
        assert day == asof
        return {"open": 11.4, "high": 11.7, "low": 11.3, "close": 11.5, "source": "tx"}

    report_dir = tmp_path / "runs"
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000002.SZ"],
        fetch_bars=fetch,
        reference_fetch=reference,
        workers=1,
        batch_size=1,
        sample_size=1,
        report_dir=report_dir,
    )
    assert calls == [("000001.SZ", asof, asof)]
    assert report["refetched_full_history"] is False
    assert report["fetch_start"] == asof.isoformat()
    assert report["coverage_start_before"] == history.isoformat()
    assert report["n_batches"] == 1
    assert report["n_targeted"] == 1
    assert report["n_skipped_covered"] == 1
    close, volume, row = _close_on(store, dataset_id, "000001.SZ", asof)
    assert close == 11.5
    assert volume == 3000
    assert float(row["limit_up"]) == limit_price(10, 0.10)
    assert float(row["adj_factor"]) == 1.5
    hist_close, hist_volume, _hist = _close_on(store, dataset_id, "000001.SZ", history)
    assert hist_close == 10
    assert hist_volume == 1000
    other_close, other_volume, _other = _close_on(store, dataset_id, "000002.SZ", asof)
    assert other_close == 20
    assert other_volume == 800
    loaded = store.load(dataset_id)
    assert loaded.content_hash != before
    assert "keep-me" in (report["coverage"]["note"] or "")
    assert "[daily-refresh]" in report["coverage"]["note"]
    for key in (
        "wall_clock_sec",
        "asof",
        "coverage",
        "volume_zero",
        "failed_symbols",
        "failure_rate",
        "daily_refresh_degraded",
        "degraded",
        "cross_check",
    ):
        assert key in report
    assert report["daily_refresh_degraded"] == "no_vipdoc"
    assert report["degraded"] is True
    assert report["failure_rate"] == 0
    assert report["failed_symbols"] == []
    assert report["volume_zero"]["n_volume_zero"] == 0
    assert "待核实" in report["volume_zero"]["unverified_note"]
    assert report["cross_check"]["n_sampled"] == 1
    assert report["cross_check"]["n_match"] == 1
    assert report["cross_check"]["blocked_ingest"] is False
    captured = capsys.readouterr()
    assert "daily_refresh_degraded=no_vipdoc" in captured.err
    assert captured.out == ""
    written = json.loads((report_dir / f"daily-refresh-{asof.isoformat()}-ds{dataset_id}.json").read_text(encoding="utf-8"))
    assert written["asof"] == asof.isoformat()
    assert written["cross_check"]["blocked_ingest"] is False
    store.close()


def test_already_fresh_does_not_fetch_or_change_hash(tmp_path):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(history, "000001.SZ", 10, 1000), _bar(asof, "000001.SZ", 11, 500)],
        _symbols([("000001.SZ", "2020-01-01")]),
    )
    before = store.load(dataset_id).content_hash
    calls = []
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ"],
        fetch_bars=lambda symbol, start, end: calls.append((symbol, start, end)) or pd.DataFrame(),
        workers=1,
        sample_size=0,
    )
    assert calls == []
    assert report["status"] == "already_fresh"
    assert report["n_targeted"] == 0
    assert report["refetched_full_history"] is False
    assert store.load(dataset_id).content_hash == before
    store.close()


def test_checkpoint_skips_confirmed_halt_and_retries_failure(tmp_path):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [
            _bar(history, "000001.SZ", 10, 1000),
            _bar(asof, "000001.SZ", 10, 0, flat=True),
            _bar(history, "000002.SZ", 20, 1000),
            _bar(asof, "000002.SZ", 20, 0, flat=True),
        ],
        _symbols([("000001.SZ", "2020-01-01"), ("000002.SZ", "2020-01-01")]),
    )
    calls: list[str] = []
    fail = {"000002.SZ"}

    def fetch(symbol, start, end):
        calls.append(symbol)
        assert (start, end) == (asof, asof)
        if symbol in fail:
            raise RuntimeError("boom")
        return _ohlc(asof, 10, 0)

    first = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000002.SZ"],
        fetch_bars=fetch,
        workers=1,
        batch_size=1,
        sample_size=0,
    )
    assert calls == ["000001.SZ", "000002.SZ"]
    assert first["n_batches"] == 1
    assert first["n_written"] == 1
    assert first["n_failed"] == 1
    assert first["failure_rate"] == 0.5
    assert first["failed_symbols"][0]["symbol"] == "000002.SZ"
    assert "待核实" in first["volume_zero"]["unverified_note"]
    assert "000002.SZ" in first["volume_zero"]["unverified_symbols"]
    assert first["volume_zero"]["n_halt"] >= 1
    _close, volume, _row = _close_on(store, dataset_id, "000001.SZ", asof)
    assert volume == 0

    calls.clear()
    second = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000002.SZ"],
        fetch_bars=fetch,
        workers=1,
        batch_size=1,
        sample_size=0,
    )
    assert calls == ["000002.SZ"]
    assert second["n_skipped_covered"] == 1
    assert second["n_failed"] == 1

    fail.clear()
    calls.clear()

    def fetch_ok(symbol, start, end):
        calls.append(symbol)
        return _ohlc(asof, 21, 4000)

    third = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000002.SZ"],
        fetch_bars=fetch_ok,
        workers=1,
        batch_size=1,
        sample_size=0,
    )
    assert calls == ["000002.SZ"]
    assert third["n_failed"] == 0
    close, volume, _row = _close_on(store, dataset_id, "000002.SZ", asof)
    assert close == 21
    assert volume == 4000
    store.close()


def test_tail_gap_uses_stock_hist_once_without_hfq(tmp_path):
    history = date(2024, 1, 2)
    covered = date(2024, 6, 3)
    asof = date(2024, 6, 5)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(history, "000001.SZ", 10, 1000), _bar(covered, "000001.SZ", 10.5, 1200)],
        _symbols([("000001.SZ", "2020-01-01")]),
    )

    class _OnlyHist:
        def __init__(self):
            self.calls = []

        def stock_hist(self, code, start, end, adjust):
            self.calls.append((code, start, end, adjust))
            return pd.DataFrame(
                {
                    "日期": ["2024-06-05"],
                    "开盘": [11.0],
                    "收盘": [11.2],
                    "最高": [11.4],
                    "最低": [10.8],
                    "成交量": [100000],
                    "成交额": [1120000.0],
                }
            )

    client = _OnlyHist()
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ"],
        provider=AkshareProvider(client=client),
        workers=4,
        sample_size=0,
    )
    assert client.calls == [("000001", "20240604", "20240605", "")]
    assert report["fetch_start"] == "2024-06-04"
    assert report["fetch_end"] == "2024-06-05"
    assert report["coverage_start_before"] == history.isoformat()
    assert report["hfq"] == "skipped"
    close, volume, _row = _close_on(store, dataset_id, "000001.SZ", asof)
    assert close == 11.2
    assert volume == 100000
    hist_close, _hist_volume, _hist = _close_on(store, dataset_id, "000001.SZ", history)
    assert hist_close == 10
    store.close()


def test_parallel_workers_flush_in_batches(tmp_path):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    names = [f"{index:06d}.SZ" for index in range(1, 5)]
    bars = []
    for symbol in names:
        bars.append(_bar(history, symbol, 10, 1000))
    store, dataset_id = _seed(tmp_path, bars, _symbols([(symbol, "2020-01-01") for symbol in names]))
    barrier = threading.Barrier(2)
    seen = []
    lock = threading.Lock()

    def fetch(symbol, start, end):
        with lock:
            seen.append(symbol)
        if symbol in {"000001.SZ", "000002.SZ"}:
            barrier.wait(timeout=2)
        return _ohlc(asof, 12, 1500)

    extends = []
    original = store.extend

    def wrapped(*args, **kwargs):
        extends.append(1)
        return original(*args, **kwargs)

    store.extend = wrapped
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=names,
        fetch_bars=fetch,
        workers=2,
        batch_size=2,
        sample_size=0,
    )
    assert report["n_written"] == 4
    assert report["n_batches"] == 2
    assert len(extends) == 2
    assert set(seen) == set(names)
    store.close()


def test_cross_check_mismatch_does_not_block_and_samples_twenty():
    asof = date(2024, 6, 4)
    symbols = [f"{index:06d}.SZ" for index in range(1, 26)]
    rows = []
    for index, symbol in enumerate(symbols, start=1):
        close = 10 + index / 10
        rows.append(
            {
                "date": asof,
                "symbol": symbol,
                "open": close,
                "high": close + 0.1,
                "low": close - 0.1,
                "close": close,
                "volume": 1000,
                "amount": close * 1000,
            }
        )
    bars = pd.DataFrame(rows)
    picked = select_sample(symbols, 20)
    assert len(picked) == 20
    assert len(set(picked)) == 20

    def reference(symbol, day):
        row = bars[bars["symbol"] == symbol].iloc[0]
        close = float(row["close"]) + (1 if symbol == picked[0] else 0)
        return {"open": float(row["open"]), "high": float(row["high"]), "low": float(row["low"]), "close": close}

    report = cross_check_asof(bars, symbols, asof, sample_size=20, reference_fetch=reference)
    assert report["n_sampled"] >= 20
    assert report["n_mismatch"] == 1
    assert report["blocked_ingest"] is False

    def broken(symbol, day):
        raise RuntimeError("down")

    errors = cross_check_asof(bars, symbols, asof, sample_size=20, reference_fetch=broken)
    assert errors["n_error"] == 20
    assert errors["blocked_ingest"] is False


def test_empty_response_is_not_a_hard_failure(tmp_path):
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(date(2024, 1, 2), "000001.SZ", 10, 1000)],
        _symbols([("000001.SZ", "2020-01-01")]),
    )
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ"],
        fetch_bars=lambda symbol, start, end: pd.DataFrame(),
        workers=1,
        sample_size=0,
    )
    assert report["n_failed"] == 0
    assert report["n_no_bar"] == 1
    assert report["failure_rate"] == 0
    assert report["status"] == "partial"
    store.close()


def test_unlisted_symbol_is_not_fetched(tmp_path):
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(date(2024, 1, 2), "000001.SZ", 10, 1000)],
        _symbols([("000001.SZ", "2020-01-01"), ("000003.SZ", "2024-12-01")]),
    )
    calls = []
    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000003.SZ"],
        fetch_bars=lambda symbol, start, end: calls.append(symbol) or _ohlc(asof, 11, 100),
        workers=1,
        sample_size=0,
    )
    assert calls == ["000001.SZ"]
    assert report["n_skipped_unlisted"] == 1
    assert report["volume_zero"]["n_unlisted"] == 1
    store.close()


def test_vipdoc_primary_and_fallbacks(tmp_path, capsys):
    history = date(2024, 1, 2)
    asof = date(2024, 6, 4)
    store, dataset_id = _seed(
        tmp_path,
        [_bar(history, "000001.SZ", 10, 1000), _bar(history, "000002.SZ", 20, 1000)],
        _symbols([("000001.SZ", "2020-01-01"), ("000002.SZ", "2020-01-01")]),
    )
    root = tmp_path / "tdx" / "vipdoc"
    lday = root / "sz" / "lday"
    lday.mkdir(parents=True)
    blob = struct.pack("<IIIIIfII", 20240604, 1150, 1170, 1130, 1155, 50000.0, 3000, 0)
    (lday / "sz000001.day").write_bytes(blob)
    (lday / "sz000002.day").write_bytes(b"\x00\x01")
    online = []

    def fetch(symbol, start, end):
        online.append(symbol)
        return _ohlc(asof, 22, 4000)

    report = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000001.SZ", "000002.SZ"],
        fetch_bars=fetch,
        workers=1,
        sample_size=0,
        vipdoc=str(tmp_path / "tdx"),
    )
    assert report["daily_refresh_degraded"] is None
    assert report["primary_source"] == "vipdoc"
    assert online == ["000002.SZ"]
    close, volume, _row = _close_on(store, dataset_id, "000001.SZ", asof)
    assert close == 11.55
    assert volume == 3000
    assert "daily_refresh_degraded=" not in capsys.readouterr().err
    direct = read_vipdoc_daily(root, "000001.SZ", asof, asof)
    assert float(direct.iloc[0]["close"]) == 11.55

    missing = tmp_path / "missing-vipdoc"
    calls = []
    degraded = run_daily_refresh(
        store,
        dataset_id=dataset_id,
        asof=asof,
        symbols=["000009.SZ"],
        fetch_bars=lambda symbol, start, end: calls.append(symbol) or _ohlc(asof, 22, 10),
        workers=1,
        sample_size=0,
        vipdoc=str(missing),
    )
    assert degraded["daily_refresh_degraded"] == "no_vipdoc"
    assert calls == ["000009.SZ"]
    assert "daily_refresh_degraded=no_vipdoc" in capsys.readouterr().err
    store.close()


def test_cli_daily_refresh_defaults_workers_and_forwards_qps(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    parser = build_parser()
    full = parser.parse_args(["ingest", "--source", "akshare", "--symbols", "000001.SZ"])
    assert full.mode == "full"
    assert full.workers == 1
    daily = parser.parse_args(
        [
            "ingest",
            "--source",
            "akshare",
            "--mode",
            "daily-refresh",
            "--asof",
            "2024-06-04",
            "--append-dataset-id",
            "3",
        ]
    )
    resolve_daily_refresh_request(daily)
    assert daily.universe == "all"
    assert daily.include_bj is False
    assert daily.sample_size == 20
    assert resolve_daily_refresh_workers(daily.workers, explicit=False) == (8, "daily-refresh-default")
    assert resolve_daily_refresh_workers(1, explicit=True) == (1, "cli")
    with pytest.raises(SystemExit, match="as-new-dataset"):
        flagged = parser.parse_args(
            [
                "ingest",
                "--source",
                "akshare",
                "--mode",
                "daily-refresh",
                "--asof",
                "2024-06-04",
                "--append-dataset-id",
                "3",
                "--as-new-dataset",
            ]
        )
        resolve_daily_refresh_request(flagged)

    seen = {}

    def fake_run(store, **kwargs):
        seen["workers"] = kwargs["workers"]
        seen["workers_source"] = kwargs["workers_source"]
        seen["symbols"] = kwargs["symbols"]
        seen["qps"] = kwargs["provider"].client.limiter.qps("sina")
        seen["sample_size"] = kwargs["sample_size"]
        return {"mode": "daily-refresh", "asof": "2024-06-04"}

    monkeypatch.setattr("ashare_quant.cli._resolve_symbols", lambda args, provider: ["000001.SZ", "830001.BJ"])
    monkeypatch.setattr("ashare_quant.cli.run_daily_refresh", fake_run)
    main(
        [
            "ingest",
            "--source",
            "akshare",
            "--mode",
            "daily-refresh",
            "--asof",
            "2024-06-04",
            "--append-dataset-id",
            "3",
            "--sina-qps",
            "3",
            "--symbols",
            "000001.SZ",
        ]
    )
    assert seen["workers"] == 8
    assert seen["workers_source"] == "daily-refresh-default"
    assert seen["qps"] == 3
    assert seen["sample_size"] == 20
    assert "daily-refresh" in capsys.readouterr().out

    main(
        [
            "ingest",
            "--source",
            "akshare",
            "--mode",
            "daily-refresh",
            "--asof",
            "2024-06-04",
            "--append-dataset-id",
            "3",
            "--workers",
            "1",
            "--symbols",
            "000001.SZ",
            "--no-cross-check",
        ]
    )
    assert seen["workers"] == 1
    assert seen["workers_source"] == "cli"
    assert seen["sample_size"] == 0
