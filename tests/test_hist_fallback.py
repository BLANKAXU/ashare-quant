"""股票日线降级：新浪失败时改用腾讯，单位对不上就不用，避免静默写错。"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from ashare_quant.cli import DATA_LIMITATIONS_NOTE
from ashare_quant.data.providers import AkshareClient, AkshareProvider, map_ohlcv
from tests.test_ingest_safety import _HistClient, _fetch_one


def _tx_bar(*, volume: float, amount: float, close: float = 10.0, day: str = "2024-01-02") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [day],
            "open": [close],
            "close": [close],
            "high": [close],
            "low": [close],
            "volume": [volume],
            "amount": [amount],
        }
    )


class _FakeAk:
    def __init__(self, sina, tx, em):
        self._sina = sina
        self._tx = tx
        self._em = em
        self.calls: list[str] = []
        self.tx_symbols: list[str] = []

    def stock_zh_a_hist_sina(self, **kwargs):
        self.calls.append("sina")
        result = self._sina() if callable(self._sina) else self._sina
        if isinstance(result, Exception):
            raise result
        return result

    def stock_zh_a_hist_tx(self, **kwargs):
        self.calls.append("tx")
        self.tx_symbols.append(kwargs.get("symbol"))
        result = self._tx() if callable(self._tx) else self._tx
        if isinstance(result, Exception):
            raise result
        return result

    def stock_zh_a_hist_em(self, **kwargs):
        self.calls.append("em")
        result = self._em() if callable(self._em) else self._em
        if isinstance(result, Exception):
            raise result
        return result


def _client(monkeypatch, fake: _FakeAk) -> AkshareClient:
    monkeypatch.setattr("ashare_quant.data.providers._ak", lambda: fake)
    # 重试打开，但不真正 sleep，也不做 QPS 等待。可重试错误会打满 3 次再降级。
    return AkshareClient(qps={"sina": 0, "tx": 0, "em": 0}, max_attempts=3, sleep=lambda _delay: None)


def test_limitations_note_mentions_tencent_fallback():
    assert "新浪" in DATA_LIMITATIONS_NOTE
    assert "腾讯" in DATA_LIMITATIONS_NOTE
    assert "手" in DATA_LIMITATIONS_NOTE


def test_sina_outage_uses_tencent_and_scales_lot_and_wanyuan(monkeypatch):
    """腾讯原始量是手、成交额是万元时，必须换成股和元，不能原样入库。"""
    fake = _FakeAk(
        sina=ConnectionError("sina down"),
        tx=_tx_bar(volume=1_000, amount=100, close=10.0),
        em=AssertionError("东财不应被调用"),
    )
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina", "sina", "sina", "tx"]
    assert fake.tx_symbols == ["sz000001"]
    assert frame.attrs["hist_source"] == "tx"
    mapped = map_ohlcv(frame)
    assert float(mapped["close"].iloc[0]) == 10.0
    assert float(mapped["volume"].iloc[0]) == 100_000
    assert float(mapped["amount"].iloc[0]) == 1_000_000
    assert mapped.attrs["volume_unit"] == "share"


def test_tencent_already_in_shares_and_yuan_is_not_scaled_again(monkeypatch):
    fake = _FakeAk(
        sina=pd.DataFrame(),
        tx=_tx_bar(volume=100_000, amount=1_000_000, close=10.0),
        em=AssertionError("东财不应被调用"),
    )
    frame = _client(monkeypatch, fake).stock_hist("688286.SH", "20240102", "20240102", "")
    assert fake.calls == ["sina", "sina", "sina", "tx"]
    assert fake.tx_symbols == ["sh688286"]
    mapped = map_ohlcv(frame)
    assert float(mapped["volume"].iloc[0]) == 100_000
    assert float(mapped["amount"].iloc[0]) == 1_000_000
    assert frame.attrs["hist_source"] == "tx"


def test_tencent_lot_with_yuan_amount_scales_volume_only(monkeypatch):
    """akshare 已把成交额换成元、但主板成交量仍是手时，只乘成交量。"""
    fake = _FakeAk(
        sina=TimeoutError("sina timeout"),
        tx=_tx_bar(volume=1_000, amount=1_000_000, close=10.0),
        em=AssertionError("东财不应被调用"),
    )
    frame = _client(monkeypatch, fake).stock_hist("000001", "20240102", "20240102", "")
    mapped = map_ohlcv(frame)
    assert float(mapped["volume"].iloc[0]) == 100_000
    assert float(mapped["amount"].iloc[0]) == 1_000_000


def test_tencent_star_share_with_wanyuan_scales_amount_only(monkeypatch):
    fake = _FakeAk(
        sina=RuntimeError("sina"),
        tx=_tx_bar(volume=100_000, amount=100, close=10.0),
        em=AssertionError("东财不应被调用"),
    )
    frame = _client(monkeypatch, fake).stock_hist("688286.SH", "20240102", "20240102", "")
    assert fake.calls == ["sina", "tx"]
    mapped = map_ohlcv(frame)
    assert float(mapped["volume"].iloc[0]) == 100_000
    assert float(mapped["amount"].iloc[0]) == 1_000_000


def test_adjusted_tencent_keeps_prices_and_does_not_rescale_volume(monkeypatch):
    """后复权收盘不能拿来判断手/股。单位换算只用于未复权。"""
    fake = _FakeAk(
        sina=ConnectionError("sina"),
        tx=_tx_bar(volume=100_000, amount=1_000_000, close=100.0),
        em=AssertionError("后复权收盘可用时不应改去东财"),
    )
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "hfq")
    assert frame.attrs["hist_source"] == "tx"
    assert float(frame["close"].iloc[0]) == 100.0
    assert float(frame["volume"].iloc[0]) == 100_000
    assert float(frame["amount"].iloc[0]) == 1_000_000


def test_unusable_sina_frame_falls_through_instead_of_being_stored(monkeypatch):
    bad = pd.DataFrame({"date": ["2024-01-02"], "close": [float("nan")], "note": ["error page"]})
    fake = _FakeAk(
        sina=bad,
        tx=_tx_bar(volume=100_000, amount=1_000_000, close=10.5),
        em=AssertionError("东财不应被调用"),
    )
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina", "tx"]
    assert frame.attrs["hist_source"] == "tx"
    assert float(frame["close"].iloc[0]) == 10.5


def test_sina_success_does_not_call_tencent(monkeypatch):
    good = _tx_bar(volume=50_000, amount=500_000, close=11.0)
    fake = _FakeAk(sina=good, tx=AssertionError("新浪已成功，不应再请求腾讯"), em=AssertionError("no em"))
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina"]
    assert frame.attrs["hist_source"] == "sina"
    assert float(frame["close"].iloc[0]) == 11.0
    mapped = map_ohlcv(frame)
    assert float(mapped["volume"].iloc[0]) == 50_000


def test_unrecognized_tencent_units_fall_through_to_eastmoney(monkeypatch):
    em = _tx_bar(volume=80_000, amount=800_000, close=12.0)
    em = em.rename(columns={"date": "日期", "open": "开盘", "close": "收盘", "high": "最高", "low": "最低", "volume": "成交量", "amount": "成交额"})
    fake = _FakeAk(
        sina=ConnectionError("sina"),
        tx=_tx_bar(volume=1, amount=1e12, close=10.0),
        em=em,
    )
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert fake.calls == ["sina", "sina", "sina", "tx", "em"]
    assert frame.attrs["hist_source"] == "em"
    assert float(frame["收盘"].iloc[0]) == 12.0
    mapped = map_ohlcv(frame)
    assert float(mapped["volume"].iloc[0]) == 80_000


def test_legacy_tencent_volume_mislabeled_as_amount_is_rejected(monkeypatch):
    legacy = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "open": [10.0],
            "close": [10.0],
            "high": [10.0],
            "low": [10.0],
            "amount": [1_000.0],
        }
    )
    em = pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "开盘": [9.0],
            "收盘": [9.5],
            "最高": [9.6],
            "最低": [8.8],
            "成交量": [8_000],
            "成交额": [76_000.0],
        }
    )
    fake = _FakeAk(sina=pd.DataFrame(), tx=legacy, em=em)
    frame = _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    assert frame.attrs["hist_source"] == "em"
    assert float(frame["收盘"].iloc[0]) == 9.5


def test_all_sources_fail_names_each_source(monkeypatch):
    fake = _FakeAk(
        sina=ConnectionError("sina down"),
        tx=TimeoutError("tx down"),
        em=RuntimeError("em down"),
    )
    with pytest.raises(RuntimeError, match="sina") as caught:
        _client(monkeypatch, fake).stock_hist("000001.SZ", "20240102", "20240102", "")
    text = str(caught.value)
    assert "tx" in text
    assert "em" in text
    assert fake.calls == ["sina", "sina", "sina", "tx", "tx", "tx", "em"]


def test_provider_records_non_sina_hist_source():
    class _TxHist(_HistClient):
        def stock_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
            frame = super().stock_hist(code, start, end, adjust)
            if adjust in {"hfq", "qfq"}:
                return frame
            frame.attrs["hist_source"] = "tx"
            return frame

    bundle = _fetch_one(_TxHist(), None)
    warnings = list(bundle.bars.attrs.get("warnings") or [])
    assert any("000001.SZ" in item and "tx" in item for item in warnings)
    assert bundle.bars["date"].map(lambda value: date.fromisoformat(str(value))).nunique() >= 1
