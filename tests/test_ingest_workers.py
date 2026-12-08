"""入库并行、按源限速和有限重试。workers=1 仍按原顺序逐只抓。"""

from __future__ import annotations

import threading
from datetime import date

import pandas as pd
import pytest

from ashare_quant.cli import apply_ingest_throttle, build_parser, ingest_qps_overrides, main
from ashare_quant.data.providers import AkshareClient, AkshareProvider, FixtureBundle
from ashare_quant.data.throttle import (
    SourceRateLimiter,
    call_with_limit,
    is_retryable_error,
)
from tests.test_hist_fallback import _FakeAk, _tx_bar
from tests.test_ingest_safety import _HistClient, _single_symbol_bundle


def _quiet_client(monkeypatch, fake: _FakeAk, **kwargs) -> AkshareClient:
    monkeypatch.setattr("ashare_quant.data.providers._ak", lambda: fake)
    options = dict(qps={"sina": 0, "tx": 0, "em": 0}, max_attempts=3, sleep=lambda _delay: None)
    options.update(kwargs)
    return AkshareClient(**options)


class _BarsClient:
    """两只股票的日线。可选在未复权入口会合，用来观察是不是真的并行。"""

    def __init__(self, *, barrier_parties: int = 0, fail_code: str = ""):
        self.fail_code = fail_code
        self.st_calls = 0
        self.st_thread = None
        self.constituent_calls: list[str] = []
        self.events: list[tuple[str, str]] = []
        self.inflight = 0
        self.max_inflight = 0
        self.lock = threading.Lock()
        self.raw_barrier = threading.Barrier(barrier_parties) if barrier_parties else None

    def st_list(self) -> pd.DataFrame:
        self.st_calls += 1
        self.st_thread = threading.current_thread()
        return pd.DataFrame({"代码": ["000001"], "名称": ["ST样本"]})

    def trade_calendar(self) -> pd.DataFrame:
        return pd.DataFrame({"trade_date": ["2024-01-02", "2024-01-03"]})

    def index_constituents(self, index_code: str) -> pd.DataFrame:
        self.constituent_calls.append(index_code)
        return pd.DataFrame({"成分券代码": ["600000"], "交易所": ["上海证券交易所"]})

    def stock_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.events.append((code, adjust))
        try:
            if self.raw_barrier is not None and adjust == "":
                self.raw_barrier.wait(timeout=2)
            if self.fail_code and code == self.fail_code:
                raise RuntimeError("boom")
            if adjust in {"hfq", "qfq"}:
                return pd.DataFrame()
            close = 10.0 if code.startswith("000001") else 20.0
            return pd.DataFrame(
                {
                    "日期": ["2024-01-02", "2024-01-03"],
                    "开盘": [close, close],
                    "收盘": [close, close],
                    "最高": [close, close],
                    "最低": [close, close],
                    "成交量": [10000, 11000],
                    "成交额": [close * 10000, close * 11000],
                }
            )
        finally:
            with self.lock:
                self.inflight -= 1

    def finance(self, symbol: str) -> pd.DataFrame:
        raise AssertionError("并行测试不应拉财务")

    def dividend_splits(self, symbol: str) -> pd.DataFrame:
        raise AssertionError("并行测试不应拉公司行为")


def _fetch(client, symbols, *, workers: int, progress: bool = False, index_code: str | None = None):
    provider = AkshareProvider(client=client)
    return provider.fetch(
        symbols,
        date(2024, 1, 2),
        date(2024, 1, 3),
        index_code=index_code,
        with_fundamentals=False,
        with_splits=False,
        progress=progress,
        workers=workers,
        name_map={"000001.SZ": "平安银行", "000002.SZ": "万科A"},
    )


def _views(bundle):
    bars = bundle.bars.reset_index(drop=True)
    symbols = bundle.symbols.reset_index(drop=True)
    warnings = list(bundle.bars.attrs.get("warnings") or [])
    return bars, symbols, warnings


def test_workers_one_keeps_serial_order_and_matches_parallel_rows():
    symbols = ["000002.SZ", "000001.SZ"]
    serial_client = _BarsClient()
    serial = _fetch(serial_client, symbols, workers=1)
    assert serial_client.max_inflight == 1
    assert serial_client.events == [
        ("000002", ""),
        ("000002", "hfq"),
        ("000001", ""),
        ("000001", "hfq"),
    ]
    assert list(serial.symbols["symbol"]) == symbols
    assert serial_client.st_calls == 1
    assert serial_client.st_thread is threading.current_thread()

    parallel_client = _BarsClient(barrier_parties=2)
    parallel = _fetch(parallel_client, symbols, workers=4)
    assert parallel_client.max_inflight >= 2
    assert parallel_client.st_calls == 1
    assert parallel_client.st_thread is threading.current_thread()
    assert parallel_client.constituent_calls == []

    left, right = _views(serial), _views(parallel)
    pd.testing.assert_frame_equal(left[0], right[0])
    pd.testing.assert_frame_equal(left[1], right[1])
    assert left[2] == right[2]
    named = parallel.symbols.set_index("symbol")
    assert named.loc["000002.SZ", "name"] == "万科A"
    assert int(named.loc["000001.SZ", "is_st"]) == 1
    assert int(named.loc["000002.SZ", "is_st"]) == 0


def test_parallel_keeps_single_st_snapshot_and_one_constituent_call():
    client = _BarsClient()
    bundle = _fetch(client, ["000002.SZ", "000001.SZ"], workers=3, index_code="000905.SH")
    assert client.st_calls == 1
    assert client.st_thread is threading.current_thread()
    assert client.constituent_calls == ["000905.SH"]
    assert set(bundle.constituents["symbol"].astype(str)) == {"600000.SH"}


def test_parallel_failure_warnings_match_serial_order():
    symbols = ["000002.SZ", "000001.SZ"]
    serial = _fetch(_BarsClient(fail_code="000001"), symbols, workers=1)
    parallel = _fetch(_BarsClient(fail_code="000001"), symbols, workers=3)
    assert list(serial.symbols["symbol"]) == ["000002.SZ"]
    left, right = _views(serial), _views(parallel)
    pd.testing.assert_frame_equal(left[0], right[0])
    pd.testing.assert_frame_equal(left[1], right[1])
    assert left[2] == right[2]
    assert any("000001.SZ" in item and "行情失败" in item for item in left[2])
    assert not any("000002.SZ" in item and "行情失败" in item for item in left[2])


def test_workers_below_one_rejected():
    with pytest.raises(ValueError, match="workers"):
        _fetch(_BarsClient(), ["000001.SZ"], workers=0)


def test_progress_serial_has_no_worker_prefix_and_parallel_does(capsys):
    _fetch(_BarsClient(), ["000002.SZ", "000001.SZ"], workers=1, progress=True)
    serial_out = capsys.readouterr().out
    assert "[1/2] 000002.SZ" in serial_out
    assert "[2/2] 000001.SZ" in serial_out
    assert "[w" not in serial_out

    _fetch(_BarsClient(), ["000002.SZ", "000001.SZ"], workers=2, progress=True)
    parallel_out = capsys.readouterr().out
    assert "[w" in parallel_out
    assert "000002.SZ" in parallel_out
    assert "000001.SZ" in parallel_out


def test_existing_single_symbol_helper_still_defaults_to_serial():
    client = _HistClient()
    bundle = AkshareProvider(client=client).fetch(
        ["000001.SZ"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        with_fundamentals=False,
        with_splits=False,
        progress=False,
    )
    assert client.adjusts == ["", "hfq"]
    assert client.constituent_calls == []
    assert not bundle.bars.empty


def test_rate_limiter_spaces_one_source_and_not_the_other():
    state = {"t": 0.0}
    slept: list[float] = []

    def clock() -> float:
        return state["t"]

    def sleep(delay: float) -> None:
        slept.append(delay)
        state["t"] += delay

    limiter = SourceRateLimiter(qps={"sina": 10, "tx": 10, "em": 8}, clock=clock, sleep=sleep)
    limiter.acquire("sina")
    limiter.acquire("sina")
    limiter.acquire("tx")
    limiter.acquire("sina")
    assert slept == [0.1, 0.1]
    assert limiter.interval("em") == pytest.approx(0.125)
    assert limiter.interval("sina") == pytest.approx(0.1)


def test_rate_limiter_serializes_same_source_across_threads():
    limiter = SourceRateLimiter(qps={"sina": 10, "tx": 5}, clock=lambda: 0.0, sleep=lambda _delay: None)
    threads = [threading.Thread(target=limiter.acquire, args=("sina",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert limiter._next["sina"] == pytest.approx(0.8)
    limiter.acquire("tx")
    assert limiter._next["tx"] == pytest.approx(0.2)
    assert limiter._next["sina"] == pytest.approx(0.8)


def test_retry_backoff_on_429_and_empty_bars_then_stop():
    assert is_retryable_error(ConnectionError("connection reset by peer"))
    assert is_retryable_error(TimeoutError("timed out"))

    class _Response:
        status_code = 429

    class _HttpError(Exception):
        def __init__(self):
            super().__init__("nope")
            self.response = _Response()

    assert is_retryable_error(_HttpError())
    assert not is_retryable_error(RuntimeError("schema mismatch"))
    assert not is_retryable_error(ValueError("腾讯成交量单位无法识别 ratio=1e6"))

    limiter = SourceRateLimiter(qps={"sina": 0}, sleep=lambda _delay: None)
    backoffs: list[float] = []
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("429 too many requests")
        return pd.DataFrame({"close": [1.0]})

    result = call_with_limit(
        "sina",
        flaky,
        limiter,
        max_attempts=3,
        sleep=lambda delay: backoffs.append(delay),
        backoff_base=0.5,
    )
    assert calls["n"] == 3
    assert backoffs == [0.5, 1.0]
    assert float(result["close"].iloc[0]) == 1.0

    empty_calls = {"n": 0}

    def always_empty():
        empty_calls["n"] += 1
        return pd.DataFrame()

    emptied = call_with_limit(
        "sina",
        always_empty,
        limiter,
        max_attempts=3,
        sleep=lambda delay: None,
        backoff_base=0.25,
    )
    assert empty_calls["n"] == 3
    assert emptied.empty

    permanent = {"n": 0}

    def bad_schema():
        permanent["n"] += 1
        raise RuntimeError("schema mismatch")

    with pytest.raises(RuntimeError, match="schema"):
        call_with_limit("tx", bad_schema, limiter, max_attempts=3, sleep=lambda delay: None)
    assert permanent["n"] == 1


def test_stock_hist_retries_sina_429_without_calling_tencent(monkeypatch):
    state = {"n": 0}

    def sina():
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("429 too many requests")
        return _tx_bar(volume=50_000, amount=500_000, close=11.0)

    fake = _FakeAk(sina=sina, tx=AssertionError("新浪恢复后不应再打腾讯"), em=AssertionError("不应打东财"))
    frame = _quiet_client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina", "sina", "sina"]
    assert frame.attrs["hist_source"] == "sina"
    assert float(frame["close"].iloc[0]) == 11.0


def test_empty_sina_retries_then_falls_through_to_tencent(monkeypatch):
    fake = _FakeAk(
        sina=pd.DataFrame(),
        tx=_tx_bar(volume=100_000, amount=1_000_000, close=10.0),
        em=AssertionError("腾讯可用时不应打东财"),
    )
    frame = _quiet_client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina", "sina", "sina", "tx"]
    assert frame.attrs["hist_source"] == "tx"


def test_st_board_is_not_retried(monkeypatch):
    calls: list[int] = []

    class _Ak:
        def stock_zh_a_st_em(self):
            calls.append(1)
            raise ConnectionError("429")

    monkeypatch.setattr("ashare_quant.data.providers._ak", lambda: _Ak())
    with pytest.raises(ConnectionError):
        AkshareClient(qps={"sina": 0, "tx": 0, "em": 0}, max_attempts=3, sleep=lambda _delay: None).st_list()
    assert calls == [1]


def test_default_qps_and_cli_override(monkeypatch):
    monkeypatch.delenv("ASHARE_SINA_QPS", raising=False)
    monkeypatch.delenv("ASHARE_TX_QPS", raising=False)
    monkeypatch.delenv("ASHARE_EM_QPS", raising=False)
    monkeypatch.delenv("ASHARE_HIST_ATTEMPTS", raising=False)
    client = AkshareClient(sleep=lambda _delay: None)
    assert client.max_attempts == 3
    assert client.limiter.qps("sina") == pytest.approx(10)
    assert client.limiter.qps("tx") == pytest.approx(10)
    assert client.limiter.qps("em") == pytest.approx(8)

    monkeypatch.setenv("ASHARE_EM_QPS", "4")
    monkeypatch.setenv("ASHARE_HIST_ATTEMPTS", "2")
    tuned = AkshareClient(sleep=lambda _delay: None)
    assert tuned.max_attempts == 2
    assert tuned.limiter.qps("em") == pytest.approx(4)
    assert tuned.limiter.qps("sina") == pytest.approx(10)

    provider = AkshareProvider(client=client)
    args = build_parser().parse_args(
        ["ingest", "--source", "akshare", "--symbols", "000001.SZ", "--em-qps", "5", "--workers", "8"]
    )
    assert args.workers == 8
    apply_ingest_throttle(provider, args)
    assert client.limiter.qps("em") == pytest.approx(5)
    assert client.limiter.qps("sina") == pytest.approx(10)
    with pytest.raises(SystemExit, match="sina-qps"):
        ingest_qps_overrides(
            build_parser().parse_args(
                ["ingest", "--source", "akshare", "--symbols", "000001.SZ", "--sina-qps", "0"]
            )
        )


def test_cli_forwards_workers_and_rejects_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    seen: dict = {}
    data = _single_symbol_bundle("000001.SZ")

    class FakeProvider:
        def fetch(self, symbols, start, end, index_code=None, **kwargs):
            seen["workers"] = kwargs.get("workers")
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
            "--workers",
            "4",
            "--name",
            "workers-forwarded",
        ]
    )
    assert seen["workers"] == 4
    assert seen["symbols"] == ["000001.SZ"]

    with pytest.raises(SystemExit, match="workers"):
        main(
            [
                "ingest",
                "--source",
                "akshare",
                "--symbols",
                "000001.SZ",
                "--workers",
                "0",
            ]
        )
