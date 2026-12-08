"""可选 tdxdata 交叉校验：手转股、超时与缺包都软失败，不参与默认入库。"""

from __future__ import annotations

import json
import sys
from datetime import date

import pandas as pd
import pytest

from ashare_quant.cli import build_parser, main
from ashare_quant.data.store import DataStore
from ashare_quant.research import tdx_check


def _rows(*items: dict) -> list[dict]:
    out = []
    for item in items:
        out.append(
            {
                "datetime": item["datetime"],
                "open": item["open"],
                "high": item["high"],
                "low": item["low"],
                "close": item["close"],
                "vol": item["vol"],
                "amount": item["amount"],
            }
        )
    return out


def _ref_bar(day: str, close: float, volume: float, amount: float, *, open_: float | None = None) -> dict:
    price = close if open_ is None else open_
    return {
        "date": day,
        "open": price,
        "high": max(price, close),
        "low": min(price, close),
        "close": close,
        "volume": volume,
        "amount": amount,
    }


def test_tdx_volume_lots_become_shares_and_invalid_dates_drop():
    frame = tdx_check.normalize_tdx_daily(
        _rows(
            {
                "datetime": "0000-00-00 00:00",
                "open": 1,
                "high": 1,
                "low": 1,
                "close": 1,
                "vol": 1,
                "amount": 1,
            },
            {
                "datetime": "2026-12-01 00:00",
                "open": 60.35,
                "high": 66.0,
                "low": 60.35,
                "close": 61.30,
                "vol": 126_626,
                "amount": 792_416_192,
            },
        )
    )
    assert list(frame["date"]) == [date(2026, 12, 1)]
    assert float(frame["volume"].iloc[0]) == 12_662_600
    assert float(frame["amount"].iloc[0]) == 792_416_192
    assert float(frame["close"].iloc[0]) == 61.30
    assert frame.attrs["volume_unit"] == "share"
    assert frame.attrs["volume_scale"] == 100


def test_fetch_passes_explicit_market_for_sz_and_sh():
    seen: list[dict] = []

    class _Client:
        def connect(self):
            return None

        def bars(self, category, code, start, count, market=None):
            seen.append({"category": category, "code": code, "start": start, "count": count, "market": market})
            return _rows(
                {
                    "datetime": "2024-06-03 00:00",
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10.5,
                    "vol": 200,
                    "amount": 210_000,
                }
            )

        def close(self):
            seen.append({"closed": True})

    sz = tdx_check.fetch_tdx_daily("000001.SZ", count=6, timeout=5, client_factory=_Client)
    assert sz["status"] == "ok"
    assert sz["market"] == 0
    assert seen[0]["market"] == 0
    assert seen[0]["code"] == "000001"
    assert seen[0]["category"] == 9
    assert seen[0]["count"] == 6
    assert float(sz["bars"]["volume"].iloc[0]) == 20_000

    seen.clear()
    sh = tdx_check.fetch_tdx_daily("688286", count=3, timeout=5, client_factory=_Client)
    assert sh["status"] == "ok"
    assert sh["symbol"] == "688286.SH"
    assert seen[0]["market"] == 1
    assert seen[0]["code"] == "688286"


def test_beijing_does_not_connect():
    def _factory():
        raise AssertionError("北交所不应连接通达信")

    result = tdx_check.fetch_tdx_daily("830000.BJ", client_factory=_factory)
    assert result["status"] == "unavailable"
    assert "北交所" in result["error"]


def test_missing_package_is_soft_failure():
    def _importer():
        raise ImportError("no tdxdata")

    result = tdx_check.fetch_tdx_daily("000001.SZ", importer=_importer)
    assert result["status"] == "unavailable"
    assert "tdxdata" in result["error"]
    assert result["bars"].empty


def test_connect_error_and_timeout_are_soft_failures():
    class _Boom:
        def connect(self):
            raise TimeoutError("connect timed out")

        def close(self):
            return None

    down = tdx_check.fetch_tdx_daily("000001.SZ", timeout=2, client_factory=_Boom)
    assert down["status"] == "unavailable"
    assert down["error"]

    class _Slow:
        def connect(self):
            return None

        def bars(self, *args, **kwargs):
            import time

            time.sleep(1.5)
            return []

        def close(self):
            return None

    slow = tdx_check.fetch_tdx_daily("000001.SZ", timeout=0.2, client_factory=_Slow)
    assert slow["status"] == "unavailable"
    assert "超时" in slow["error"]


def test_latest_close_flags_store_placeholder_mismatch():
    tdx = tdx_check.normalize_tdx_daily(
        _rows(
            {
                "datetime": "2026-12-07 00:00",
                "open": 51.55,
                "high": 54.06,
                "low": 49.00,
                "close": 49.70,
                "vol": 73_425,
                "amount": 376_589_792,
            },
            {
                "datetime": "2026-12-08 00:00",
                "open": 49.70,
                "high": 59.64,
                "low": 48.01,
                "close": 58.84,
                "vol": 144_965,
                "amount": 812_150_016,
            },
        )
    )
    store = pd.DataFrame(
        [
            _ref_bar("2026-12-07", 49.70, volume=7_342_573, amount=376_589_799, open_=51.55),
            _ref_bar("2026-12-08", 49.70, volume=0, amount=0, open_=49.70),
        ]
    )
    store.loc[0, "high"] = 54.06
    store.loc[0, "low"] = 49.00
    report = tdx_check.assemble_cross_check("688286.SH", {"status": "ok", "bars": tdx, "error": None, "market": 1}, [("store", store)])
    assert report["status"] == "mismatch"
    latest = report["latest_close"]
    assert latest["date"] == "2026-12-08"
    assert latest["tdx_close"] == 58.84
    store_latest = latest["by_source"]["store"]
    assert store_latest["close"] == 49.70
    assert store_latest["placeholder"] is True
    assert store_latest["match"] is False
    assert report["exit_code"] == 1
    assert "不构成投资建议" in report["disclaimer"]


def test_overlap_within_lot_rounding_is_ok_and_absent_session_is_not_a_hard_mismatch():
    tdx = tdx_check.normalize_tdx_daily(
        _rows(
            {
                "datetime": "2026-12-01 00:00",
                "open": 60.35,
                "high": 66.0,
                "low": 60.35,
                "close": 61.30,
                "vol": 126_626,
                "amount": 792_416_192,
            },
            {
                "datetime": "2026-12-03 00:00",
                "open": 61.0,
                "high": 61.63,
                "low": 57.93,
                "close": 58.95,
                "vol": 77_827,
                "amount": 463_279_648,
            },
        )
    )
    store = pd.DataFrame(
        [
            {
                "date": "2026-12-01",
                "open": 60.35,
                "high": 66.0,
                "low": 60.35,
                "close": 61.30,
                "volume": 12_662_670,
                "amount": 792_416_184,
            }
        ]
    )
    report = tdx_check.assemble_cross_check(
        "688286.SH",
        {"status": "ok", "bars": tdx, "error": None, "market": 1},
        [("store", store)],
    )
    assert report["status"] == "ok"
    assert report["exit_code"] == 0
    assert report["latest_close"]["date"] == "2026-12-03"
    assert report["latest_close"]["by_source"]["store"]["absent"] is True
    assert report["comparisons"]["store"]["overlap"] == 1


def test_pyproject_keeps_tdxdata_optional(tmp_path):
    import tomllib
    from pathlib import Path

    text = Path("pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(text)
    deps = " ".join(project["project"]["dependencies"])
    assert "tdxdata" not in deps
    extra = project["project"]["optional-dependencies"]["tdx"]
    assert any(item.startswith("tdxdata") for item in extra)


def test_importing_core_does_not_import_tdxdata():
    sys.modules.pop("tdxdata", None)
    import ashare_quant.cli
    import ashare_quant.data.providers

    assert "tdxdata" not in sys.modules
    assert ashare_quant.cli is not None
    assert ashare_quant.data.providers is not None


def test_cli_cross_check_soft_fails_without_touching_akshare(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))

    def _unavailable(symbol, **kwargs):
        return {
            "status": "unavailable",
            "symbol": "000001.SZ",
            "market": 0,
            "error": "未安装可选依赖 tdxdata",
            "bars": pd.DataFrame(),
            "volume_unit": "share",
            "volume_scale": 100,
        }

    def _akshare(*args, **kwargs):
        raise AssertionError("tdxdata 不可用时不应再请求 akshare")

    monkeypatch.setattr(tdx_check, "fetch_tdx_daily", _unavailable)
    monkeypatch.setattr(tdx_check, "load_akshare_bars", _akshare)
    main(["research", "cross-check", "--symbol", "000001.SZ", "--akshare", "--timeout", "5"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "unavailable"
    assert "tdxdata" in payload["error"]


def test_cli_cross_check_compares_store_latest_close(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))
    bars = pd.DataFrame(
        [
            {
                "date": date(2024, 6, 3),
                "symbol": "000001.SZ",
                "open": 10.0,
                "high": 10.5,
                "low": 9.8,
                "close": 10.2,
                "volume": 20_000,
                "amount": 204_000,
                "adj_factor": 1.0,
                "limit_up": None,
                "limit_down": None,
                "is_suspended": False,
                "split_ratio": 1.0,
            }
        ]
    )
    symbols = pd.DataFrame(
        [{"symbol": "000001.SZ", "name": "平安银行", "asset_type": "stock", "exchange": "SZ", "list_date": "2024-06-03", "delist_date": "", "lot_size": 100, "limit_pct": 0.1, "is_st": 0}]
    )
    store = DataStore(tmp_path / "data" / "store")
    dataset = store.ingest(
        name="one",
        source="akshare",
        bars=bars,
        symbols=symbols,
        calendar=[date(2024, 6, 3)],
        constituents=pd.DataFrame(columns=["index_code", "symbol", "in_date", "out_date"]),
        fundamentals=pd.DataFrame(columns=["symbol", "report_period", "announce_date", "bps"]),
    )
    store.close()

    def _fetch(symbol, **kwargs):
        frame = tdx_check.normalize_tdx_daily(
            _rows(
                {
                    "datetime": "2024-06-03 00:00",
                    "open": 10,
                    "high": 10.5,
                    "low": 9.8,
                    "close": 10.2,
                    "vol": 200,
                    "amount": 204_000,
                }
            )
        )
        return {
            "status": "ok",
            "symbol": symbol,
            "market": 0,
            "error": None,
            "bars": frame,
            "volume_unit": "share",
            "volume_scale": 100,
        }

    monkeypatch.setattr(tdx_check, "fetch_tdx_daily", _fetch)
    main(["research", "cross-check", "--symbol", "000001", "--dataset-id", str(dataset.id), "--bars", "5"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["latest_close"]["tdx_close"] == 10.2
    assert payload["latest_close"]["by_source"]["store"]["match"] is True


def test_cli_mismatch_exits_nonzero(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ASHARE_QUANT_HOME", str(tmp_path))

    def _fetch(symbol, **kwargs):
        frame = tdx_check.normalize_tdx_daily(
            _rows(
                {
                    "datetime": "2024-06-03 00:00",
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 12.0,
                    "vol": 200,
                    "amount": 200_000,
                }
            )
        )
        return {"status": "ok", "symbol": symbol, "market": 0, "error": None, "bars": frame, "volume_unit": "share", "volume_scale": 100}

    monkeypatch.setattr(tdx_check, "fetch_tdx_daily", _fetch)
    monkeypatch.setattr(
        tdx_check,
        "load_akshare_bars",
        lambda *args, **kwargs: pd.DataFrame([_ref_bar("2024-06-03", 10.0, volume=20_000, amount=200_000)]),
    )
    with pytest.raises(SystemExit) as caught:
        main(["research", "cross-check", "--symbol", "000001.SZ", "--akshare"])
    assert caught.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "mismatch"
    assert payload["latest_close"]["tdx_close"] == 12.0
    assert payload["latest_close"]["by_source"]["akshare"]["close"] == 10.0


def test_cross_check_parser_defaults():
    parser = build_parser()
    args = parser.parse_args(["research", "cross-check", "--symbol", "688286.SH", "--dataset-id", "6"])
    assert args.study == "cross-check"
    assert args.bars == 10
    assert args.timeout == 30
    assert args.akshare is False
    assert args.dataset_id == 6
