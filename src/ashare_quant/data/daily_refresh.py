"""asof 日全市场日线增量。只补当日和 store 认定的缺口，不重拉已覆盖的多年历史。

线上抓取走 ``client.stock_hist``（未复权一根），因此用上入库已有的
``--workers`` 和分源限速。不拉后复权、财务和公司行为。每批 ``store.extend``
落盘，中断后重跑只补还没写上的票。

本地 vipdoc 只是 δ-2 钩子：目录不可用时打印 ``daily_refresh_degraded=no_vipdoc``
并继续线上日更。
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ashare_quant.data.providers import board_rules, infer_asset_type, map_ohlcv
from ashare_quant.data.store import DataStore
from ashare_quant.data.vipdoc import read_vipdoc_daily, resolve_vipdoc_root
from ashare_quant.models import BAR_COLUMNS, as_date, limit_price, listed_on, symbol_meta

logger = logging.getLogger(__name__)

# 省略 --workers 时，日更用 8 条线程去打满已有的分源限速。full 入库默认仍是 1。
DAILY_REFRESH_DEFAULT_WORKERS = 8
PRICE_ABS_TOL = 0.02
_CHECKPOINT_VERSION = 1
_NOTE_MARKER = "[daily-refresh]"

_AUDIT_KEYS = (
    "mode",
    "asof",
    "dataset_id",
    "wall_clock_sec",
    "coverage",
    "volume_zero",
    "failed_symbols",
    "failure_rate",
    "daily_refresh_degraded",
    "degraded",
    "cross_check",
)


def plan_fetch_window(store: DataStore, dataset_id: int, asof: date) -> tuple[date, date, tuple]:
    """只返回 asof 当日，或 ``missing_range(asof, asof)`` 认定的缺口。

    缺口在覆盖区间之后时，起点是已有末日的下一天，不会退回数据集第一天。
    日期已经落在覆盖区间内（含 volume=0 的 densify 占位）时，窗口就是 asof 当天。
    """
    miss_start, miss_end = store.missing_range(dataset_id, asof, asof)
    if miss_start is None or miss_end is None:
        return asof, asof, (None, None)
    start = as_date(miss_start) or asof
    end = as_date(miss_end) or asof
    if end > asof:
        end = asof
    if start > end:
        start = asof
    cov = store.coverage(dataset_id)
    have_start = as_date(cov.get("start")) if cov.get("start") else None
    # missing_range 在两端都缺时会把起点放回请求日。这里请求的就是 asof，
    # 再夹一次，避免任何路径把窗口扩成数据集起点。
    if have_start is not None and start < have_start and end >= have_start:
        return asof, asof, (asof, asof)
    return start, end, (start, end)


def is_placeholder_record(record: dict) -> bool:
    """densify 占位：量是 0，开高低收是同一价格。"""
    try:
        volume = float(record["volume"])
        prices = [float(record[name]) for name in ("open", "high", "low", "close")]
    except (TypeError, ValueError, KeyError):
        return False
    if abs(volume) > 1e-6:
        return False
    return max(prices) - min(prices) <= 1e-6


def symbol_needs_refresh(
    group: pd.DataFrame | None,
    *,
    fetch_start: date,
    fetch_end: date,
    asof: date,
    completed: bool,
) -> bool:
    """已完成的票，或窗口里每个交易日都有非占位 K 线时，不再抓。"""
    if completed:
        return False
    if group is None or group.empty:
        return True
    by_day: dict[date, dict] = {}
    for record in group.to_dict("records"):
        day = as_date(record.get("date"))
        if day is not None:
            by_day[day] = record
    required = _weekdays(fetch_start, fetch_end)
    if fetch_start <= asof <= fetch_end and asof not in required:
        required.append(asof)
    if not required:
        required = [asof]
    for day in required:
        record = by_day.get(day)
        if record is None or is_placeholder_record(record):
            return True
    return False


def select_sample(symbols: list[str], n: int) -> list[str]:
    """按代码顺序均匀抽 n 只。不足 n 时全取。"""
    ordered: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        if symbol not in seen:
            seen.add(symbol)
            ordered.append(symbol)
    if n <= 0 or not ordered:
        return []
    if len(ordered) <= n:
        return ordered
    if n == 1:
        return [ordered[0]]
    step = (len(ordered) - 1) / (n - 1)
    picked: list[str] = []
    picked_seen: set[str] = set()
    for index in range(n):
        symbol = ordered[round(index * step)]
        if symbol not in picked_seen:
            picked_seen.add(symbol)
            picked.append(symbol)
    return picked


def run_daily_refresh(
    store: DataStore,
    *,
    dataset_id: int,
    asof: date,
    symbols: list[str],
    provider=None,
    fetch_bars=None,
    reference_fetch=None,
    workers: int = 1,
    workers_source: str = "cli",
    batch_size: int = 200,
    sample_size: int = 20,
    vipdoc: str | None = None,
    report_dir: Path | None = None,
    enable_tdx: bool = False,
    progress: bool = True,
) -> dict:
    """抓 asof（及缺口）并 upsert 进 ``dataset_id``。返回审计字典，也打印 JSON 由 CLI 负责。"""
    if int(workers) < 1:
        raise ValueError("workers 必须 >= 1")
    if int(batch_size) < 1:
        raise ValueError("batch_size 必须 >= 1")
    started = time.perf_counter()
    asof = as_date(asof)
    if asof is None:
        raise ValueError("asof 不是有效日期")
    symbols = [str(symbol) for symbol in symbols if str(symbol).strip()]
    if not symbols:
        raise ValueError("daily-refresh 没有证券")

    vipdoc_root, degraded_reason = resolve_vipdoc_root(vipdoc)
    if degraded_reason:
        _log_degraded(degraded_reason)
    online = fetch_bars
    if online is None:
        if provider is None:
            from ashare_quant.data.providers import AkshareProvider

            provider = AkshareProvider()
        client = provider.client

        def online(symbol: str, start: date, end: date) -> pd.DataFrame:
            return fetch_online_window(client, symbol, start, end)

    vipdoc_fallbacks: list[str] = []
    if vipdoc_root is None:
        fetch_impl = online
        primary_source = "online"
    else:
        primary_source = "vipdoc"
        fallback_lock = threading.Lock()

        def fetch_impl(symbol: str, start: date, end: date) -> pd.DataFrame:
            try:
                local = read_vipdoc_daily(vipdoc_root, symbol, start, end)
            except NotImplementedError as exc:
                logger.warning("vipdoc 读取未实现，改走线上 %s: %s", symbol, exc)
                with fallback_lock:
                    vipdoc_fallbacks.append(symbol)
                return online(symbol, start, end)
            if local is None or local.empty:
                with fallback_lock:
                    vipdoc_fallbacks.append(symbol)
                return online(symbol, start, end)
            return local

    fetch_start, fetch_end, missing = plan_fetch_window(store, dataset_id, asof)
    cov_before = store.coverage(dataset_id)
    dataset = store.load(dataset_id)
    meta = symbol_meta(dataset.symbols) if len(dataset.symbols) else {}
    checkpoint_path = _checkpoint_path(store.root, dataset_id, asof)
    completed = _load_completed(checkpoint_path, dataset_id, asof, fetch_start, fetch_end)
    priors = _prior_states(dataset.bars, fetch_start)

    targeted: list[str] = []
    skipped_covered = 0
    skipped_unlisted: list[str] = []
    window_groups = _groups_in_window(dataset.bars, fetch_start, fetch_end)
    for symbol in symbols:
        info = meta.get(symbol)
        if info is not None and not listed_on(info, asof):
            skipped_unlisted.append(symbol)
            continue
        if symbol_needs_refresh(
            window_groups.get(symbol),
            fetch_start=fetch_start,
            fetch_end=fetch_end,
            asof=asof,
            completed=symbol in completed,
        ):
            targeted.append(symbol)
        else:
            skipped_covered += 1

    if progress:
        print(
            f"日更 asof={asof.isoformat()} 窗口 {fetch_start.isoformat()}..{fetch_end.isoformat()} "
            f"待补 {len(targeted)} / 宇宙 {len(symbols)}，workers={int(workers)}（{workers_source}）。"
            "线上只走未复权 stock_hist（已有分源限速），不重拉已覆盖历史。",
            file=sys.stderr,
            flush=True,
        )

    failed: list[dict] = []
    no_bar: list[str] = []
    written_symbols: list[str] = []
    confirmed_zero: set[str] = set()
    n_batches = 0
    name_map = {}
    if provider is not None:
        name_map = {str(key): str(value) for key, value in (getattr(provider, "_universe_names", {}) or {}).items()}

    def flush(batch_frames: list[pd.DataFrame], batch_symbols: list[str]) -> None:
        nonlocal n_batches
        if not batch_frames:
            _save_checkpoint(
                checkpoint_path,
                dataset_id=dataset_id,
                asof=asof,
                fetch_start=fetch_start,
                fetch_end=fetch_end,
                completed=completed,
                failed=failed,
            )
            return
        frame = pd.concat(batch_frames, ignore_index=True)
        new_symbols = _new_symbol_frame(frame, meta, name_map)
        days = sorted({day for day in (as_date(value) for value in frame["date"]) if day is not None})
        store.extend(
            dataset_id,
            bars=frame,
            symbols=new_symbols if new_symbols is not None else None,
            calendar=days,
            note=None,
        )
        n_batches += 1
        completed.update(batch_symbols)
        _save_checkpoint(
            checkpoint_path,
            dataset_id=dataset_id,
            asof=asof,
            fetch_start=fetch_start,
            fetch_end=fetch_end,
            completed=completed,
            failed=failed,
        )

    pending_frames: list[pd.DataFrame] = []
    pending_symbols: list[str] = []
    step = int(batch_size)
    for offset in range(0, len(targeted), step):
        chunk = targeted[offset : offset + step]
        fetched = _fetch_many(chunk, fetch_impl, fetch_start, fetch_end, workers=int(workers))
        for symbol, frame, error in fetched:
            if error:
                if error == "empty":
                    no_bar.append(symbol)
                else:
                    failed.append({"symbol": symbol, "error": error[:300]})
                continue
            try:
                bars = _bars_for_symbol(
                    symbol,
                    frame,
                    fetch_start=fetch_start,
                    fetch_end=fetch_end,
                    prior=priors.get(symbol, (None, 1.0)),
                    meta=meta.get(symbol),
                )
            except Exception as exc:
                failed.append({"symbol": symbol, "error": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            if bars.empty:
                no_bar.append(symbol)
                continue
            asof_rows = bars[bars["date"].map(as_date) == asof]
            if not asof_rows.empty and float(asof_rows.iloc[-1]["volume"]) <= 1e-6:
                confirmed_zero.add(symbol)
            pending_frames.append(bars)
            pending_symbols.append(symbol)
        flush(pending_frames, pending_symbols)
        written_symbols.extend(pending_symbols)
        pending_frames = []
        pending_symbols = []
        if progress and targeted:
            print(
                f"日更 checkpoint {min(offset + step, len(targeted))}/{len(targeted)} "
                f"已写 {len(written_symbols)} 失败 {len(failed)}",
                file=sys.stderr,
                flush=True,
            )

    final = store.load(dataset_id)
    tdx_fetch = make_tdx_sampler() if enable_tdx else None
    if reference_fetch is None and sample_size > 0 and provider is not None:
        client = provider.client

        def reference_fetch(symbol: str, day: date) -> dict:
            return fetch_reference_ohlc(client, symbol, day)

    cross = cross_check_asof(
        final.bars,
        symbols,
        asof,
        sample_size=int(sample_size),
        reference_fetch=reference_fetch,
        tdx_fetch=tdx_fetch,
    )
    volume_zero = summarize_asof_volume(
        final.bars,
        final.symbols,
        symbols,
        asof,
        confirmed_zero=confirmed_zero,
        no_bar=set(no_bar),
        skipped_unlisted=set(skipped_unlisted),
    )
    targeted_n = len(targeted)
    failure_rate = round((len(failed) / targeted_n) if targeted_n else 0.0, 6)
    wall = round(time.perf_counter() - started, 3)
    status = "already_fresh" if targeted_n == 0 else ("partial" if failed or no_bar else "ok")
    summary = (
        f"asof={asof.isoformat()} written={len(written_symbols)} failed={len(failed)} "
        f"failure_rate={failure_rate} degraded={degraded_reason or 'no'} "
        f"window={fetch_start.isoformat()}..{fetch_end.isoformat()}"
    )
    existing_note = cov_before.get("note") if isinstance(cov_before, dict) else ""
    store.update_note(dataset_id, merge_daily_note(existing_note, summary))
    coverage = store.coverage(dataset_id)
    report = {
        "mode": "daily-refresh",
        "status": status,
        "asof": asof.isoformat(),
        "dataset_id": int(dataset_id),
        "wall_clock_sec": wall,
        "fetch_start": fetch_start.isoformat(),
        "fetch_end": fetch_end.isoformat(),
        "store_missing_range": [None if item is None else item.isoformat() for item in missing],
        "refetched_full_history": False,
        "coverage_start_before": cov_before.get("start"),
        "degraded": degraded_reason is not None,
        "daily_refresh_degraded": degraded_reason,
        "primary_source": primary_source,
        "vipdoc_fallback_symbols": vipdoc_fallbacks,
        "workers": int(workers),
        "workers_source": workers_source,
        "rate_limit": "stock_hist 使用 AkshareClient 的新浪/腾讯/东财分源限速；日更不另起一套",
        "fundamentals": "skipped",
        "splits": "skipped",
        "hfq": "skipped",
        "st_snapshot": "skipped",
        "coverage": coverage,
        "n_universe": len(symbols),
        "n_targeted": targeted_n,
        "n_skipped_covered": skipped_covered,
        "n_skipped_unlisted": len(skipped_unlisted),
        "n_written": len(written_symbols),
        "n_failed": len(failed),
        "n_no_bar": len(no_bar),
        "failure_rate": failure_rate,
        "failure_rate_basis": "exceptions / targeted；空表记 no_bar，重跑会再试，不计入失败率",
        "failed_symbols": failed,
        "no_bar_symbols": no_bar,
        "volume_zero": volume_zero,
        "cross_check": cross,
        "n_batches": n_batches,
        "checkpoint": str(checkpoint_path),
    }
    for key in _AUDIT_KEYS:
        if key not in report:
            raise RuntimeError(f"审计缺少 {key}")
    store.write_manifest(dataset_id)
    if report_dir is not None:
        _write_report(Path(report_dir), dataset_id, asof, report)
    return report


def fetch_online_window(client, symbol: str, start: date, end: date) -> pd.DataFrame:
    """只拉未复权窗口。``stock_hist`` / ``etf_hist`` 自带 PR#8 的分源限速。

    不请求后复权。复权因子沿用库里上一根，避免把日更打成两次全市场请求。
    """
    code = symbol.split(".")[0]
    start_text = start.strftime("%Y%m%d")
    end_text = end.strftime("%Y%m%d")
    if infer_asset_type(symbol) == "etf":
        raw = client.etf_hist(code, start_text, end_text, "")
    else:
        raw = client.stock_hist(code, start_text, end_text, "")
    frame = map_ohlcv(raw)
    return _clip_ohlc(frame, start, end)


def fetch_reference_ohlc(client, symbol: str, asof: date) -> dict:
    """抽样对照：先腾讯、再新浪，各只看 asof 一根。有限速器就用它。"""
    from ashare_quant.data.hist_sources import fetch_daily_hist
    from ashare_quant.data.providers import _ak, _sina_symbol

    ak = _ak()
    sina = _sina_symbol(symbol)
    text = asof.strftime("%Y%m%d")
    guard = getattr(client, "_guard", None)

    def limited(source: str, fn):
        if guard is None:
            return fn()
        return guard(source, fn)

    frame = fetch_daily_hist(
        [
            (
                "tx",
                lambda: limited(
                    "tx",
                    lambda: ak.stock_zh_a_hist_tx(symbol=sina, start_date=text, end_date=text, adjust=""),
                ),
            ),
            (
                "sina",
                lambda: limited(
                    "sina",
                    lambda: ak.stock_zh_a_hist_sina(
                        symbol=sina, period="daily", start_date=text, end_date=text, adjust=""
                    ),
                ),
            ),
        ],
        symbol=sina,
        normalize_tx=True,
    )
    mapped = _clip_ohlc(map_ohlcv(frame), asof, asof)
    if mapped.empty:
        raise RuntimeError("抽样源没有 asof 日")
    row = mapped.iloc[-1]
    return {
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "source": str(getattr(frame, "attrs", {}).get("hist_source") or ""),
    }


def make_tdx_sampler(timeout: float = 3.0):
    """可选 tdxdata 抽样。第一次不可用就停，避免 20 次超时拖垮日更。"""
    state = {"on": True}

    def fetch(symbol: str, day: date) -> dict | None:
        if not state["on"]:
            return None
        from ashare_quant.research.tdx_check import fetch_tdx_daily

        result = fetch_tdx_daily(symbol, count=8, timeout=timeout)
        if result.get("status") != "ok":
            state["on"] = False
            return None
        bars = result.get("bars")
        if bars is None or getattr(bars, "empty", True):
            return None
        hit = bars[bars["date"].map(as_date) == day]
        if hit.empty:
            return None
        row = hit.iloc[-1]
        return {
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "source": "tdxdata",
        }

    return fetch


def cross_check_asof(
    bars: pd.DataFrame,
    symbols: list[str],
    asof: date,
    *,
    sample_size: int,
    reference_fetch=None,
    tdx_fetch=None,
) -> dict:
    """对照 asof 的 OHLC。对不上或抽源失败只写入报告，``blocked_ingest`` 恒为 false。"""
    traded: list[str] = []
    others: list[str] = []
    asof_rows = _asof_rows(bars, asof)
    for symbol in symbols:
        row = asof_rows.get(symbol)
        if row is None:
            continue
        if float(row["volume"]) > 1e-6:
            traded.append(symbol)
        else:
            others.append(symbol)
    # 优先抽有成交的，便于看 OHLC；不够再补 volume=0。
    pool = traded + others
    picked = select_sample(pool, sample_size)
    mismatches: list[dict] = []
    errors: list[dict] = []
    n_match = 0
    for symbol in picked:
        stored = asof_rows.get(symbol)
        quotes: list[dict] = []
        local_errors: list[str] = []
        for label, fetch in (("reference", reference_fetch), ("tdxdata", tdx_fetch)):
            if fetch is None:
                continue
            try:
                quote = fetch(symbol, asof)
            except Exception as exc:
                local_errors.append(f"{label}:{exc}")
                continue
            if not quote:
                local_errors.append(f"{label}:empty")
                continue
            quotes.append({"label": label, **quote})
        if stored is None:
            errors.append({"symbol": symbol, "error": "no stored bar"})
            continue
        if not quotes:
            errors.append({"symbol": symbol, "error": "; ".join(local_errors) or "no quote"})
            continue
        bad = []
        for quote in quotes:
            fields = _ohlc_diff(stored, quote)
            if fields:
                bad.append({"source": quote.get("source") or quote["label"], "fields": fields})
        if bad:
            mismatches.append({"symbol": symbol, "diffs": bad})
        else:
            n_match += 1
    return {
        "n_sampled": len(picked),
        "n_match": n_match,
        "n_mismatch": len(mismatches),
        "n_error": len(errors),
        "blocked_ingest": False,
        "mismatches": mismatches[:30],
        "errors": errors[:30],
        "tdxdata": "used" if tdx_fetch is not None else "skipped",
        "price_abs_tol": PRICE_ABS_TOL,
    }


def summarize_asof_volume(
    bars: pd.DataFrame,
    symbols_frame: pd.DataFrame,
    universe: list[str],
    asof: date,
    *,
    confirmed_zero: set[str] | None = None,
    no_bar: set[str] | None = None,
    skipped_unlisted: set[str] | None = None,
) -> dict:
    """asof 日 volume=0 占比。停牌/未上市和说不清的占位分开。"""
    confirmed_zero = confirmed_zero or set()
    no_bar = no_bar or set()
    skipped_unlisted = skipped_unlisted or set()
    meta = symbol_meta(symbols_frame) if symbols_frame is not None and len(symbols_frame) else {}
    rows = _asof_rows(bars, asof)
    n_zero = 0
    n_halt = 0
    n_unlisted = 0
    unverified: list[str] = []
    n_bars = 0
    for symbol in universe:
        info = meta.get(symbol)
        if symbol in skipped_unlisted or (info is not None and not listed_on(info, asof)):
            n_unlisted += 1
            continue
        row = rows.get(symbol)
        if row is None:
            unverified.append(symbol)
            continue
        n_bars += 1
        volume = float(row["volume"])
        if volume > 1e-6:
            continue
        n_zero += 1
        if symbol in confirmed_zero:
            n_halt += 1
            continue
        if bool(row.get("is_suspended")) and not is_placeholder_record(row):
            n_halt += 1
            continue
        unverified.append(symbol)
    listed = max(len(universe) - n_unlisted, 0)
    unverified = list(dict.fromkeys(unverified))
    unconfirmed_zero = max(n_zero - n_halt, 0)
    return {
        "n_asof_bars": n_bars,
        "n_volume_zero": n_zero,
        "ratio": round(n_zero / listed, 6) if listed else 0.0,
        "n_halt": n_halt,
        "n_unlisted": n_unlisted,
        "n_halt_or_unlisted": n_halt + n_unlisted,
        "n_unverified": len(unverified),
        "ratio_excluding_halt_unlisted": round(unconfirmed_zero / listed, 6) if listed else 0.0,
        "unverified_symbols": unverified[:500],
        "unverified_truncated": max(0, len(unverified) - 500),
        "unverified_note": "待核实：volume=0 且本次没拿到源确认，或 asof 日没进行情。可能是 densify 占位，也可能是停牌。",
        "n_no_bar": len(no_bar),
    }


def merge_daily_note(existing: str | None, summary: str) -> str:
    lines = [line for line in str(existing or "").splitlines() if _NOTE_MARKER not in line]
    lines.append(f"{_NOTE_MARKER} {summary}")
    return "\n".join(line for line in lines if line is not None).strip()


def _log_degraded(reason: str) -> None:
    line = f"daily_refresh_degraded={reason}"
    logger.warning(line)
    print(line, file=sys.stderr, flush=True)


def _weekdays(start: date, end: date) -> list[date]:
    days: list[date] = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _groups_in_window(bars: pd.DataFrame, start: date, end: date) -> dict[str, pd.DataFrame]:
    if bars is None or bars.empty:
        return {}
    frame = bars.copy()
    frame["date"] = frame["date"].map(as_date)
    frame = frame[(frame["date"] >= start) & (frame["date"] <= end)]
    if frame.empty:
        return {}
    return {str(symbol): group for symbol, group in frame.groupby("symbol", sort=False)}


def _prior_states(bars: pd.DataFrame, fetch_start: date) -> dict[str, tuple[float | None, float]]:
    priors: dict[str, tuple[float | None, float]] = {}
    if bars is None or bars.empty:
        return priors
    ordered = bars.copy()
    ordered["date"] = ordered["date"].map(as_date)
    ordered = ordered[ordered["date"] < fetch_start].sort_values(["symbol", "date"])
    for symbol, group in ordered.groupby("symbol", sort=False):
        prev_close = None
        prev_factor = 1.0
        for record in group.to_dict("records"):
            try:
                factor = float(record.get("adj_factor") or 0)
            except (TypeError, ValueError):
                factor = 0.0
            if factor > 0:
                prev_factor = factor
            try:
                close = float(record["close"])
            except (TypeError, ValueError, KeyError):
                continue
            if not bool(record.get("is_suspended")) and close > 0:
                prev_close = close
        priors[str(symbol)] = (prev_close, prev_factor)
    return priors


def _fetch_many(symbols, fetch_fn, start: date, end: date, *, workers: int):
    def once(symbol: str):
        try:
            frame = fetch_fn(symbol, start, end)
        except Exception as exc:
            return symbol, None, f"{type(exc).__name__}: {exc}"
        if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
            return symbol, None, "empty"
        return symbol, frame, None

    if workers <= 1 or len(symbols) <= 1:
        return [once(symbol) for symbol in symbols]
    slots: list = [None] * len(symbols)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(index, pool.submit(once, symbol)) for index, symbol in enumerate(symbols)]
        for index, future in futures:
            slots[index] = future.result()
    return slots


def _clip_ohlc(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount"])
    out = frame.copy()
    out["date"] = out["date"].map(as_date)
    out = out[(out["date"] >= start) & (out["date"] <= end)]
    return out.reset_index(drop=True)


def _bars_for_symbol(
    symbol: str,
    frame: pd.DataFrame,
    *,
    fetch_start: date,
    fetch_end: date,
    prior: tuple[float | None, float],
    meta: dict | None,
) -> pd.DataFrame:
    clipped = _clip_ohlc(frame, fetch_start, fetch_end)
    if clipped.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    for column in ("open", "high", "low", "close", "volume"):
        if column not in clipped.columns:
            raise ValueError(f"{symbol} 日线缺少 {column}")
    if "amount" not in clipped.columns:
        clipped["amount"] = pd.NA
    asset = str((meta or {}).get("asset_type") or infer_asset_type(symbol))
    _, default_pct = board_rules(symbol, asset)
    pct = (meta or {}).get("limit_pct")
    try:
        limit_pct_value = float(pct) if pct is not None else float(default_pct)
    except (TypeError, ValueError):
        limit_pct_value = float(default_pct)
    prev_close, prev_factor = prior
    clipped = clipped.sort_values("date")
    rows = []
    prev = prev_close
    factor = prev_factor if prev_factor and prev_factor > 0 else 1.0
    for record in clipped.to_dict("records"):
        volume = float(record["volume"]) if pd.notna(record["volume"]) else 0.0
        close = float(record["close"])
        amount = record.get("amount")
        try:
            amount_value = float(amount) if amount is not None and pd.notna(amount) else volume * close
        except (TypeError, ValueError):
            amount_value = volume * close
        suspended = volume <= 1e-6
        if prev is None or suspended:
            limit_up = pd.NA
            limit_down = pd.NA
        else:
            limit_up = limit_price(prev, limit_pct_value)
            limit_down = limit_price(prev, -limit_pct_value)
        rows.append(
            {
                "date": as_date(record["date"]),
                "symbol": symbol,
                "open": float(record["open"]),
                "high": float(record["high"]),
                "low": float(record["low"]),
                "close": close,
                "volume": volume,
                "amount": amount_value,
                "adj_factor": factor,
                "limit_up": limit_up,
                "limit_down": limit_down,
                "is_suspended": suspended,
                "split_ratio": 1.0,
            }
        )
        if not suspended and close > 0:
            prev = close
    return pd.DataFrame(rows, columns=BAR_COLUMNS)


def _new_symbol_frame(bars: pd.DataFrame, meta: dict, name_map: dict) -> pd.DataFrame | None:
    fresh = sorted({str(symbol) for symbol in bars["symbol"].astype(str).tolist() if str(symbol) not in meta})
    if not fresh:
        return None
    rows = []
    for symbol in fresh:
        part = bars[bars["symbol"].astype(str) == symbol]
        asset = infer_asset_type(symbol)
        lot, pct = board_rules(symbol, asset)
        list_date = min(day for day in (as_date(value) for value in part["date"]) if day is not None)
        rows.append(
            {
                "symbol": symbol,
                "name": name_map.get(symbol) or symbol,
                "asset_type": asset,
                "exchange": symbol.split(".")[-1],
                "list_date": list_date.isoformat(),
                "delist_date": "",
                "lot_size": lot,
                "limit_pct": pct,
                "is_st": 0,
            }
        )
    return pd.DataFrame(rows)


def _asof_rows(bars: pd.DataFrame, asof: date) -> dict[str, dict]:
    if bars is None or bars.empty:
        return {}
    frame = bars.copy()
    frame["date"] = frame["date"].map(as_date)
    frame = frame[frame["date"] == asof]
    rows = {}
    for record in frame.to_dict("records"):
        rows[str(record["symbol"])] = record
    return rows


def _ohlc_diff(stored: dict, quote: dict) -> list[str]:
    bad = []
    for field in ("open", "high", "low", "close"):
        try:
            if abs(float(stored[field]) - float(quote[field])) > PRICE_ABS_TOL:
                bad.append(field)
        except (TypeError, ValueError, KeyError):
            bad.append(field)
    return bad


def _checkpoint_path(root: Path, dataset_id: int, asof: date) -> Path:
    return root / "checkpoints" / f"daily-refresh-{int(dataset_id)}-{asof.isoformat()}.json"


def _load_completed(path: Path, dataset_id: int, asof: date, fetch_start: date, fetch_end: date) -> set[str]:
    if not path.is_file():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if int(payload.get("dataset_id") or 0) != int(dataset_id):
        return set()
    if payload.get("asof") != asof.isoformat():
        return set()
    if payload.get("fetch_start") != fetch_start.isoformat() or payload.get("fetch_end") != fetch_end.isoformat():
        return set()
    return {str(symbol) for symbol in payload.get("completed") or []}


def _save_checkpoint(path, *, dataset_id, asof, fetch_start, fetch_end, completed, failed) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _CHECKPOINT_VERSION,
        "dataset_id": int(dataset_id),
        "asof": asof.isoformat(),
        "fetch_start": fetch_start.isoformat(),
        "fetch_end": fetch_end.isoformat(),
        "completed": sorted(completed),
        "failed": failed,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_report(directory: Path, dataset_id: int, asof: date, report: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"daily-refresh-{asof.isoformat()}-ds{int(dataset_id)}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path
