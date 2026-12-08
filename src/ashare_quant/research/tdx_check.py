"""用可选的 tdxdata（通达信 2026-09 新协议）对照最近日线。

不参与默认入库。未安装、超时或连不上时返回 status=unavailable，退出码 0。
成交量按「手」×100 换成股；成交额保持元。不使用官方 TdxAiData，也不需要 Key。
"""

from __future__ import annotations

import json
import threading
from datetime import date

import pandas as pd

from ashare_quant.data.providers import to_exchange_symbol
from ashare_quant.models import as_date

DISCLAIMER = (
    "研究交叉校验，不是官方行情，不构成投资建议，也不能据此下单。"
    "tdxdata 是通达信新协议的第三方逆向客户端，接口可能失效。"
)
LIMITATIONS = (
    "只核对单只股票的最近若干根未复权日线。"
    "成交量按手×100 换成股（探针里各板块都是手，若以后有例外会在成交量上对不上）。"
    "成交额按元比较，允许浮点误差。"
    "北交所不支持。不拉全市场，也不调用东财风险警示板。"
    "对照源还没有最新一根时只标记 absent，不单独判失败；价格或量对不上则 mismatch。"
)
TDX_DAILY_CATEGORY = 9
VOLUME_LOT_TO_SHARE = 100
_PRICE_FIELDS = ("open", "high", "low", "close")


def normalize_tdx_daily(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """tdxdata 日线：vol 是手，amount 是元。丢掉无效日期。"""
    records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    parsed: list[dict] = []
    for record in records:
        day = _bar_date(record.get("datetime") or record.get("date"))
        if day is None:
            continue
        try:
            vol = float(record.get("vol", record.get("volume")))
            amount = float(record.get("amount"))
            prices = {name: float(record[name]) for name in _PRICE_FIELDS}
        except (TypeError, ValueError, KeyError):
            continue
        if not all(np_finite(value) for value in (*prices.values(), vol, amount)):
            continue
        parsed.append({"date": day, **prices, "volume": vol * VOLUME_LOT_TO_SHARE, "amount": amount})
    columns = ["date", "open", "high", "low", "close", "volume", "amount"]
    frame = pd.DataFrame(parsed, columns=columns)
    if not frame.empty:
        frame = frame.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    frame.attrs["volume_unit"] = "share"
    frame.attrs["volume_scale"] = VOLUME_LOT_TO_SHARE
    return frame


def fetch_tdx_daily(
    symbol: str,
    *,
    count: int = 10,
    timeout: float = 30.0,
    client_factory=None,
    importer=None,
) -> dict:
    """拉最近 count 根日线。缺包、超时、连不上都是 unavailable，不抛给入库。"""
    symbol = to_exchange_symbol(symbol)
    if symbol.endswith(".BJ"):
        return _unavailable(symbol, "通达信新协议不支持北交所")
    if count < 1:
        raise ValueError("bars 必须 >= 1")
    if timeout <= 0:
        raise ValueError("timeout 必须 > 0")
    market = 1 if symbol.endswith(".SH") else 0
    code = symbol.split(".")[0]
    if client_factory is None:
        try:
            module = (importer or _import_tdxdata)()
        except ImportError as exc:
            return _unavailable(symbol, f"未安装可选依赖 tdxdata（pip install -e \".[tdx]\"）。{exc}", market=market)
        client_cls = module.TdxClient

        def client_factory():
            return client_cls()

    box: dict = {}

    def _run() -> None:
        client = None
        try:
            client = client_factory()
            client.connect()
            box["rows"] = client.bars(TDX_DAILY_CATEGORY, code, 0, int(count), market=market)
        except Exception as exc:
            box["error"] = exc
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    worker = threading.Thread(target=_run, name="tdx-daily", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return _unavailable(symbol, f"通达信请求超时（{timeout:g} 秒）", market=market)
    if "error" in box:
        return _unavailable(symbol, f"通达信不可达: {box['error']}", market=market)
    frame = normalize_tdx_daily(box.get("rows") or [])
    if frame.empty:
        return _unavailable(symbol, "通达信没有返回有效日线", market=market)
    return {
        "status": "ok",
        "symbol": symbol,
        "market": market,
        "error": None,
        "bars": frame,
        "volume_unit": "share",
        "volume_scale": VOLUME_LOT_TO_SHARE,
    }


def load_akshare_bars(symbol: str, start: date, end: date) -> pd.DataFrame:
    """对照用的 akshare 日线（仍走新浪 → 腾讯 → 东财）。只在 cross-check 显式要求时调用。"""
    from ashare_quant.data.providers import AkshareClient, map_ohlcv

    raw = AkshareClient().stock_hist(
        symbol.split(".")[0],
        start.strftime("%Y%m%d"),
        end.strftime("%Y%m%d"),
        "",
    )
    mapped = map_ohlcv(raw)
    mapped["date"] = mapped["date"].map(as_date)
    return mapped


def assemble_cross_check(
    symbol: str,
    fetch_result: dict,
    references: list[tuple[str, pd.DataFrame]],
    *,
    price_tol: float = 0.02,
) -> dict:
    symbol = to_exchange_symbol(symbol)
    report = {
        "symbol": symbol,
        "status": "unavailable",
        "exit_code": 0,
        "error": fetch_result.get("error"),
        "market": fetch_result.get("market"),
        "volume_unit": "share",
        "volume_scale": VOLUME_LOT_TO_SHARE,
        "disclaimer": DISCLAIMER,
        "limitations": LIMITATIONS,
        "latest_close": None,
        "comparisons": {},
        "bars": [],
    }
    if fetch_result.get("status") != "ok":
        return report
    bars = normalize_tdx_daily(fetch_result["bars"]) if "vol" in getattr(fetch_result["bars"], "columns", []) else fetch_result["bars"]
    bars = _prepare(bars)
    report["bars"] = _records(bars)
    report["error"] = None
    latest_day = bars["date"].iloc[-1]
    latest_close = float(bars["close"].iloc[-1])
    by_source: dict[str, dict] = {}
    comparisons: dict[str, dict] = {}
    mismatch = False
    for name, reference in references:
        compared = _compare_one(bars, reference, price_tol=price_tol)
        comparisons[name] = {
            "overlap": compared["overlap"],
            "match": compared["match"],
            "mismatches": compared["mismatches"],
        }
        by_source[name] = _latest_against(bars, reference, latest_day, latest_close, price_tol=price_tol)
        if not compared["match"]:
            mismatch = True
    report["comparisons"] = comparisons
    report["latest_close"] = {
        "date": latest_day.isoformat(),
        "tdx_close": latest_close,
        "by_source": by_source,
    }
    report["status"] = "mismatch" if mismatch else "ok"
    report["exit_code"] = 1 if mismatch else 0
    return report


def run_cross_check_command(args) -> None:
    symbol = to_exchange_symbol(args.symbol)
    dataset_id = int(getattr(args, "dataset_id", 0) or 0)
    use_akshare = bool(getattr(args, "akshare", False))
    if not dataset_id and not use_akshare:
        raise SystemExit("cross-check 需要 --dataset-id 或 --akshare 作为对照")
    fetched = fetch_tdx_daily(symbol, count=int(args.bars), timeout=float(args.timeout))
    references: list[tuple[str, pd.DataFrame]] = []
    if fetched["status"] == "ok" and dataset_id:
        references.append(("store", _load_store_bars(dataset_id, symbol)))
    if fetched["status"] == "ok" and use_akshare:
        start = fetched["bars"]["date"].min()
        end = fetched["bars"]["date"].max()
        references.append(("akshare", load_akshare_bars(symbol, start, end)))
    report = assemble_cross_check(symbol, fetched, references, price_tol=float(getattr(args, "price_tol", 0.02)))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["exit_code"]:
        raise SystemExit(int(report["exit_code"]))


def _load_store_bars(dataset_id: int, symbol: str) -> pd.DataFrame:
    from ashare_quant.data.store import DataStore
    from ashare_quant.paths import store_dir

    store = DataStore(store_dir())
    try:
        try:
            dataset = store.load(dataset_id)
        except KeyError as exc:
            raise SystemExit(str(exc)) from exc
    finally:
        store.close()
    bars = dataset.bars
    bars = bars[bars["symbol"].astype(str) == symbol]
    if bars.empty:
        raise SystemExit(f"数据集 {dataset_id} 中没有 {symbol}")
    return bars


def _import_tdxdata():
    import tdxdata

    return tdxdata


def _unavailable(symbol: str, error: str, market: int | None = None) -> dict:
    return {
        "status": "unavailable",
        "symbol": symbol,
        "market": market,
        "error": error,
        "bars": _empty_bars(),
        "volume_unit": "share",
        "volume_scale": VOLUME_LOT_TO_SHARE,
    }


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])


def _bar_date(value) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.startswith("0000"):
        return None
    try:
        day = as_date(text)
    except (TypeError, ValueError):
        return None
    if day is None or day.year < 1990:
        return None
    return day


def np_finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    rename = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"}
    out = out.rename(columns=rename)
    out["date"] = out["date"].map(_bar_date)
    for column in ("open", "high", "low", "close", "volume", "amount"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["date", "close"])
    out = out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return out


def _records(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for record in frame.to_dict("records"):
        rows.append(
            {
                "date": record["date"].isoformat(),
                "open": float(record["open"]),
                "high": float(record["high"]),
                "low": float(record["low"]),
                "close": float(record["close"]),
                "volume": float(record["volume"]),
                "amount": float(record["amount"]),
            }
        )
    return rows


def _is_placeholder(open_: float, high: float, low: float, close: float, volume: float) -> bool:
    return volume == 0 and open_ == high == low == close


def _volume_ok(tdx_volume: float, ref_volume: float) -> bool:
    return abs(tdx_volume - ref_volume) <= max(150.0, 0.002 * abs(ref_volume))


def _amount_ok(tdx_amount: float, ref_amount: float) -> bool:
    return abs(tdx_amount - ref_amount) <= max(500.0, 0.001 * abs(ref_amount))


def _compare_one(tdx: pd.DataFrame, reference: pd.DataFrame, *, price_tol: float) -> dict:
    right = _prepare(reference)
    merged = tdx.merge(right, on="date", how="inner", suffixes=("_tdx", "_ref"))
    mismatches: list[dict] = []
    for record in merged.to_dict("records"):
        day = record["date"].isoformat()
        for field in _PRICE_FIELDS:
            diff = abs(float(record[f"{field}_tdx"]) - float(record[f"{field}_ref"]))
            if diff > price_tol:
                mismatches.append({"date": day, "field": field, "tdx": float(record[f"{field}_tdx"]), "reference": float(record[f"{field}_ref"]), "diff": diff})
        if not _volume_ok(float(record["volume_tdx"]), float(record["volume_ref"])):
            mismatches.append(
                {
                    "date": day,
                    "field": "volume",
                    "tdx": float(record["volume_tdx"]),
                    "reference": float(record["volume_ref"]),
                    "diff": abs(float(record["volume_tdx"]) - float(record["volume_ref"])),
                }
            )
        if not _amount_ok(float(record["amount_tdx"]), float(record["amount_ref"])):
            mismatches.append(
                {
                    "date": day,
                    "field": "amount",
                    "tdx": float(record["amount_tdx"]),
                    "reference": float(record["amount_ref"]),
                    "diff": abs(float(record["amount_tdx"]) - float(record["amount_ref"])),
                }
            )
    return {"overlap": int(len(merged)), "match": not mismatches, "mismatches": mismatches[:30]}


def _latest_against(
    tdx: pd.DataFrame,
    reference: pd.DataFrame,
    latest_day: date,
    latest_close: float,
    *,
    price_tol: float,
) -> dict:
    right = _prepare(reference)
    hit = right[right["date"] == latest_day]
    if hit.empty:
        return {"absent": True, "match": True, "placeholder": False, "close": None, "close_diff": None}
    row = hit.iloc[-1]
    ref_close = float(row["close"])
    close_diff = abs(latest_close - ref_close)
    placeholder = _is_placeholder(float(row["open"]), float(row["high"]), float(row["low"]), ref_close, float(row["volume"]))
    compared = _compare_one(tdx[tdx["date"] == latest_day], hit, price_tol=price_tol)
    return {
        "absent": False,
        "match": bool(compared["match"] and close_diff <= price_tol),
        "placeholder": bool(placeholder),
        "close": ref_close,
        "close_diff": close_diff,
    }
