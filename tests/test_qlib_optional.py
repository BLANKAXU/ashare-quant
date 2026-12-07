from datetime import date

import pytest

from ashare_quant.qlib_adapter import export_qlib_bundle, qlib_reference_close, to_qlib_instrument
from ashare_quant.sample_data import build_fixture_bundle


def test_qlib_reads_exported_close(tmp_path):
    pytest.importorskip("qlib")
    bundle = build_fixture_bundle()
    calendar = [date.fromisoformat(item) for item in bundle["calendar"]["trade_date"] if item >= "2023-03-01"]
    dest = export_qlib_bundle(bundle["bars"], bundle["symbols"], calendar, tmp_path / "qlib")
    frame = qlib_reference_close(dest, to_qlib_instrument("000001.SZ"))
    assert frame is not None
    closes = frame["$close"].dropna()
    raw = bundle["bars"]
    raw = raw[raw["symbol"] == "000001.SZ"]["close"].astype(float)
    assert len(closes) == len(raw)
    assert abs(float(closes.iloc[0]) - float(raw.iloc[0])) < 1e-3
    lagged = frame["Ref($close, 1)"].dropna()
    assert abs(float(lagged.iloc[0]) - float(raw.iloc[0])) < 1e-3
