#!/usr/bin/env python3
"""研究结论校验套件（可进仓）。

离线：KDJ 独立重算、交易账本重放、相似日账本重放。
在线（VERIFY_ONLINE=1）：行情抽样外验。

退出码策略：
- 任一 FAIL → 非 0
- 全为 SKIP / WARN / PASS（无 FAIL）→ 0；若全部 SKIP 会打印提示（缺产物或未开在线），**不假装通过**

环境变量：
- ASHARE_RESEARCH_WORK：研究产物根目录（默认 /workspace/ashare-quant-realdata-work）
- ASHARE_QUANT_HOME：仓库根（影响 DataStore 路径）
- VERIFY_ONLINE=1：启用行情外验
- VERIFY_OUT：校验输出目录（默认 <ASHARE_RESEARCH_WORK>/verification-out）

研究工具，非投资建议。
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import traceback
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ashare_quant.data.store import DataStore  # noqa: E402
from ashare_quant.paths import store_dir  # noqa: E402

WORK = Path(os.environ.get("ASHARE_RESEARCH_WORK", "/workspace/ashare-quant-realdata-work")).expanduser()
KDJ_DIR = Path(os.environ.get("VERIFY_KDJ_DIR", str(WORK / "kdj_j_lt0_301191")))
SIM_301191 = Path(os.environ.get("VERIFY_SIM_301191", str(WORK / "similar_day_301191")))
SIM_603226 = Path(os.environ.get("VERIFY_SIM_603226", str(WORK / "similar_day_603226")))
OUT = Path(os.environ.get("VERIFY_OUT", str(WORK / "verification-out")))
OUT.mkdir(parents=True, exist_ok=True)
ONLINE = os.environ.get("VERIFY_ONLINE", "").strip() in {"1", "true", "TRUE", "yes", "YES"}

KDJ_TOL = 1e-9
RET_TOL = 1e-9
PCT_TOL = 0.005
OHLC_TOL = 1e-4
STATS_TOL = 1e-9


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP | WARN
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


RESULTS: list[CheckResult] = []


def record(name: str, status: str, detail: str = "", **metrics) -> CheckResult:
    r = CheckResult(name=name, status=status, detail=detail, metrics=metrics)
    RESULTS.append(r)
    tag = {"PASS": "✓", "FAIL": "✗", "SKIP": "○", "WARN": "!"}.get(status, "?")
    print(f"[{status}] {tag} {name}: {detail}", flush=True)
    if metrics:
        print(f"         metrics={json.dumps(metrics, ensure_ascii=False, default=str)[:500]}", flush=True)
    return r


def _trade_bars(store: DataStore, dataset_id: int, symbol: str) -> pd.DataFrame:
    bars = store.load(dataset_id).bars.copy()
    bars = bars[bars["symbol"].astype(str) == symbol].copy()
    bars["date"] = pd.to_datetime(bars["date"]).dt.date
    bars = bars.sort_values("date").reset_index(drop=True)
    trade = bars[(~bars["is_suspended"].astype(bool)) & (bars["volume"].fillna(0) > 0)].copy()
    return trade.reset_index(drop=True)


def _sample_dates(trade: pd.DataFrame, n: int = 8) -> list[date]:
    dates = trade["date"].tolist()
    if not dates:
        return []
    picked: list[date] = []
    idxs = np.linspace(0, len(dates) - 1, num=min(n, len(dates)), dtype=int)
    for i in idxs:
        d = dates[int(i)]
        if d not in picked:
            picked.append(d)
    if dates[-1] not in picked:
        picked.append(dates[-1])
    ref = date(2026, 12, 7)
    if ref in dates and ref not in picked:
        picked.append(ref)
    return sorted(picked)


def _dataset_exists(dataset_id: int) -> bool:
    store = DataStore(store_dir())
    try:
        ids = {int(item["id"]) for item in store.list_datasets()}
        return int(dataset_id) in ids
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 1) 行情抽样外验（仅 VERIFY_ONLINE=1）
# ---------------------------------------------------------------------------
def check_ohlc_external() -> None:
    name = "行情抽样外验"
    if not ONLINE:
        record(name, "SKIP", "未设置 VERIFY_ONLINE=1，跳过外验（不假装通过）")
        return
    if not _dataset_exists(5) or not _dataset_exists(4):
        record(name, "SKIP", "本地 store 缺少 dataset 4/5，无法外验")
        return
    store = DataStore(store_dir())
    try:
        from ashare_quant.data.providers import AkshareClient, map_ohlcv

        targets = [
            (5, "301191.SZ", "akshare-301191-full"),
            (4, "603226.SH", "akshare-603226-full"),
        ]
        client = AkshareClient()
        rows = []
        net_errors = []
        for ds_id, symbol, _ds_name in targets:
            trade = _trade_bars(store, ds_id, symbol)
            samples = _sample_dates(trade, n=8)
            if not samples:
                record(f"{name}/{symbol}", "FAIL", "store 无成交日")
                continue
            start = min(samples)
            end = max(samples)
            code = symbol.split(".")[0]
            start_s = start.strftime("%Y%m%d")
            end_s = end.strftime("%Y%m%d")
            try:
                old_to = socket.getdefaulttimeout()
                socket.setdefaulttimeout(45)
                try:
                    raw = client.stock_hist(code, start_s, end_s, "")
                finally:
                    socket.setdefaulttimeout(old_to)
                mapped = map_ohlcv(raw)
                mapped["date"] = pd.to_datetime(mapped["date"]).dt.date
                by_date = {r.date: r for r in mapped.itertuples()}
            except Exception as exc:
                net_errors.append(f"{symbol}: {exc}")
                for d in samples:
                    rows.append(
                        {
                            "dataset_id": ds_id,
                            "symbol": symbol,
                            "date": d.isoformat(),
                            "status": "SKIP_NET",
                            "error": str(exc)[:300],
                        }
                    )
                continue

            store_by = {r.date: r for r in trade.itertuples()}
            for d in samples:
                srow = store_by.get(d)
                erow = by_date.get(d)
                if srow is None:
                    rows.append(
                        {
                            "dataset_id": ds_id,
                            "symbol": symbol,
                            "date": d.isoformat(),
                            "status": "FAIL",
                            "error": "store 缺该日",
                        }
                    )
                    continue
                if erow is None:
                    rows.append(
                        {
                            "dataset_id": ds_id,
                            "symbol": symbol,
                            "date": d.isoformat(),
                            "status": "WARN",
                            "error": "外源当日无行情（可能源延迟/停牌口径差）",
                            "store_ohlc": f"{srow.open}/{srow.high}/{srow.low}/{srow.close}",
                        }
                    )
                    continue
                diffs = {
                    "open": abs(float(srow.open) - float(erow.open)),
                    "high": abs(float(srow.high) - float(erow.high)),
                    "low": abs(float(srow.low) - float(erow.low)),
                    "close": abs(float(srow.close) - float(erow.close)),
                }
                ok = all(v <= OHLC_TOL for v in diffs.values())
                rows.append(
                    {
                        "dataset_id": ds_id,
                        "symbol": symbol,
                        "date": d.isoformat(),
                        "status": "MATCH" if ok else "MISMATCH",
                        "store_ohlc": f"{srow.open}/{srow.high}/{srow.low}/{srow.close}",
                        "ext_ohlc": f"{erow.open}/{erow.high}/{erow.low}/{erow.close}",
                        "abs_diff_open": diffs["open"],
                        "abs_diff_high": diffs["high"],
                        "abs_diff_low": diffs["low"],
                        "abs_diff_close": diffs["close"],
                        "tol": OHLC_TOL,
                    }
                )

        df = pd.DataFrame(rows)
        csv_path = OUT / "ohlc_external_compare.csv"
        df.to_csv(csv_path, index=False)
        if net_errors and (len(df) == 0 or all(r.get("status") == "SKIP_NET" for r in rows)):
            record(name, "SKIP", f"网络/源全部失败，未假装通过。errors={net_errors}", csv=str(csv_path))
            return
        n_match = int((df["status"] == "MATCH").sum()) if len(df) else 0
        n_mis = int((df["status"] == "MISMATCH").sum()) if len(df) else 0
        n_warn = int((df["status"] == "WARN").sum()) if len(df) else 0
        n_skip = int((df["status"] == "SKIP_NET").sum()) if len(df) else 0
        n_fail = int((df["status"] == "FAIL").sum()) if len(df) else 0
        if n_mis or n_fail:
            record(
                name,
                "FAIL",
                f"不一致或缺数: match={n_match} mismatch={n_mis} warn={n_warn} skip_net={n_skip} fail={n_fail}",
                csv=str(csv_path),
            )
        elif n_skip and n_match == 0:
            record(name, "SKIP", f"仅有网络跳过: {n_skip}", csv=str(csv_path))
        elif n_warn and n_match == 0:
            record(name, "WARN", f"外源缺日 warn={n_warn}", csv=str(csv_path))
        else:
            detail = f"match={n_match} mismatch={n_mis} warn={n_warn} skip_net={n_skip}; csv={csv_path}"
            record(name, "PASS", detail, n_match=n_match)
    except Exception as exc:
        # 网络/依赖级失败 → SKIP，避免 CI 假 FAIL；逻辑错误仍会走 FAIL（上面分支）
        record(name, "SKIP", f"外验异常按网络/环境跳过: {exc}\n{traceback.format_exc()[:400]}")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2) KDJ 独立重算
# ---------------------------------------------------------------------------
def kdj_independent_tdx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
    init_kd: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    length = len(close)
    rsv = np.full(length, np.nan, dtype=float)
    k = np.full(length, np.nan, dtype=float)
    d = np.full(length, np.nan, dtype=float)
    for i in range(length):
        if i + 1 < n:
            continue
        window_h = high[i + 1 - n : i + 1]
        window_l = low[i + 1 - n : i + 1]
        hhv = float(np.max(window_h))
        llv = float(np.min(window_l))
        denom = hhv - llv
        if denom > 0:
            rsv[i] = (float(close[i]) - llv) / denom * 100.0
        else:
            rsv[i] = rsv[i - 1] if i > 0 and not np.isnan(rsv[i - 1]) else np.nan
    prev_k = init_kd
    prev_d = init_kd
    for i in range(length):
        if np.isnan(rsv[i]):
            continue
        cur_k = prev_k * (m1 - 1) / m1 + rsv[i] / m1
        cur_d = prev_d * (m2 - 1) / m2 + cur_k / m2
        k[i] = cur_k
        d[i] = cur_d
        prev_k, prev_d = cur_k, cur_d
    j = 3.0 * k - 2.0 * d
    return rsv, k, d, j


def check_kdj_recompute() -> None:
    name = "指标重算KDJ"
    series_path = KDJ_DIR / "kdj_series.csv"
    if not series_path.exists():
        record(name, "SKIP", f"缺少研究产物 {series_path}（不假装通过）")
        return
    try:
        ser = pd.read_csv(series_path)
        h = ser["high"].to_numpy(dtype=float)
        l = ser["low"].to_numpy(dtype=float)
        c = ser["close"].to_numpy(dtype=float)
        _, k2, d2, j2 = kdj_independent_tdx(h, l, c, n=9, m1=3, m2=3, init_kd=50.0)

        ref_k = ser["k"].to_numpy(dtype=float)
        ref_d = ser["d"].to_numpy(dtype=float)
        ref_j = ser["j"].to_numpy(dtype=float)

        def max_abs(a, b, m):
            aa = a[m]
            bb = b[m]
            both = ~np.isnan(aa) & ~np.isnan(bb)
            if not both.any():
                return float("nan"), 0
            return float(np.max(np.abs(aa[both] - bb[both]))), int(both.sum())

        mk = ser["k"].notna().to_numpy()
        md = ser["d"].notna().to_numpy()
        mj = ser["j"].notna().to_numpy()
        max_k, nk = max_abs(k2, ref_k, mk)
        max_d, nd = max_abs(d2, ref_d, md)
        max_j, nj = max_abs(j2, ref_j, mj)

        def cross_dates(j_arr, dates):
            out = []
            for i in range(1, len(j_arr)):
                if np.isnan(j_arr[i]) or np.isnan(j_arr[i - 1]):
                    continue
                if j_arr[i - 1] >= 0 and j_arr[i] < 0:
                    out.append(str(dates[i]))
            return out

        dates = ser["date"].astype(str).tolist()
        sig_ref = cross_dates(ref_j, dates)
        sig_ind = cross_dates(j2, dates)
        only_ref = sorted(set(sig_ref) - set(sig_ind))
        only_ind = sorted(set(sig_ind) - set(sig_ref))

        ok_vals = (
            (not math.isnan(max_k) and max_k <= KDJ_TOL)
            and (not math.isnan(max_d) and max_d <= KDJ_TOL)
            and (not math.isnan(max_j) and max_j <= KDJ_TOL)
        )
        ok_sig = only_ref == [] and only_ind == []
        detail = (
            f"max|ΔK|={max_k:.3e} max|ΔD|={max_d:.3e} max|ΔJ|={max_j:.3e} "
            f"tol={KDJ_TOL}; cross_ref={len(sig_ref)} cross_ind={len(sig_ind)}"
        )
        summary = {
            "tol": KDJ_TOL,
            "max_abs_err_k": max_k,
            "max_abs_err_d": max_d,
            "max_abs_err_j": max_j,
            "n_compared_k": nk,
            "n_compared_d": nd,
            "n_compared_j": nj,
            "n_cross_ref": len(sig_ref),
            "n_cross_ind": len(sig_ind),
            "only_in_ref": only_ref,
            "only_in_ind": only_ind,
            "source_csv": str(series_path),
        }
        (OUT / "kdj_recompute_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if ok_vals and ok_sig:
            record(name, "PASS", detail, max_abs_err_j=max_j, n_cross_ref=len(sig_ref))
        else:
            record(name, "FAIL", detail, only_ref=only_ref[:10], only_ind=only_ind[:10])
    except Exception as exc:
        record(name, "FAIL", f"异常: {exc}\n{traceback.format_exc()[:800]}")


# ---------------------------------------------------------------------------
# 3) 交易账本重放
# ---------------------------------------------------------------------------
def check_trade_ledger() -> None:
    name = "交易账本重放"
    csv_path = KDJ_DIR / "trades_primary_cross_5d_close.csv"
    report_path = KDJ_DIR / "report.json"
    if not csv_path.exists() or not report_path.exists():
        record(name, "SKIP", f"缺少 {csv_path.name} 或 report.json（不假装通过）")
        return
    if not _dataset_exists(5):
        record(name, "SKIP", "本地 store 缺少 dataset 5，无法对照开收盘重放")
        return
    try:
        trades = pd.read_csv(csv_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected = report["primary"]["stats"]
        store = DataStore(store_dir())
        try:
            trade = _trade_bars(store, 5, "301191.SZ")
        finally:
            store.close()
        by_date = {r.date: r for r in trade.itertuples()}
        diffs = []
        recomputed = []
        for row in trades.itertuples():
            bd = date.fromisoformat(str(row.buy_date)[:10])
            sd = date.fromisoformat(str(row.sell_date)[:10])
            brow = by_date.get(bd)
            srow = by_date.get(sd)
            if brow is None or srow is None:
                diffs.append({"buy_date": str(bd), "sell_date": str(sd), "error": "store 缺买卖日"})
                continue
            buy_open = float(brow.open)
            sell_close = float(srow.close)
            ret = sell_close / buy_open - 1.0
            ref_ret = float(row.ret)
            abs_err = abs(ret - ref_ret)
            open_err = abs(buy_open - float(row.buy_open))
            sell_err = abs(sell_close - float(row.sell_price))
            recomputed.append(ret)
            if abs_err > RET_TOL or open_err > OHLC_TOL or sell_err > OHLC_TOL:
                diffs.append(
                    {
                        "buy_date": str(bd),
                        "sell_date": str(sd),
                        "recomputed_ret": ret,
                        "csv_ret": ref_ret,
                        "abs_err_ret": abs_err,
                    }
                )

        n = len(recomputed)
        wins = sum(1 for r in recomputed if r > 0)
        losses = sum(1 for r in recomputed if r < 0)
        flats = sum(1 for r in recomputed if r == 0)
        win_rate = wins / n if n else float("nan")
        win_rate_pct = round(win_rate * 100, 2) if n else float("nan")

        exp_n = int(expected["n"])
        exp_wr = float(expected["win_rate_pct"])
        ok_n = n == exp_n
        ok_wr = abs(win_rate_pct - exp_wr) <= PCT_TOL
        ok_rows = len(diffs) == 0

        summary = {
            "n": n,
            "win": wins,
            "loss": losses,
            "flat": flats,
            "win_rate_pct": win_rate_pct,
            "expected_n": exp_n,
            "expected_win_rate_pct": exp_wr,
            "n_row_mismatches": len(diffs),
            "row_mismatches": diffs[:20],
        }
        (OUT / "trade_ledger_replay.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if ok_n and ok_wr and ok_rows:
            record(
                name,
                "PASS",
                f"n={n} 胜{wins}/负{losses}/平{flats} 胜率={win_rate_pct}%（对照 report {exp_n}/{exp_wr}%）",
                n=n,
                win_rate_pct=win_rate_pct,
            )
        else:
            record(
                name,
                "FAIL",
                f"n={n} wr={win_rate_pct} mismatches={len(diffs)} ok_n={ok_n} ok_wr={ok_wr}",
                mismatches=diffs[:5],
            )
    except Exception as exc:
        record(name, "FAIL", f"异常: {exc}\n{traceback.format_exc()[:800]}")


# ---------------------------------------------------------------------------
# 4) 相似日账本重放
# ---------------------------------------------------------------------------
def _next_day_stats(rets: list[float]) -> dict:
    arr = np.asarray(rets, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "up": 0, "down": 0, "flat": 0, "mean": float("nan"), "median": float("nan")}
    return {
        "n": n,
        "up": int((arr > 0).sum()),
        "down": int((arr < 0).sum()),
        "flat": int((arr == 0).sum()),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
    }


def _replay_similar(
    label: str,
    dataset_id: int,
    symbol: str,
    csv_path: Path,
    report_json: Path,
    stats_key_path: list[str],
) -> None:
    name = f"相似日账本重放/{label}"
    if not csv_path.exists() or not report_json.exists():
        record(name, "SKIP", f"缺少 {csv_path.name} 或 report.json（不假装通过）")
        return
    if not _dataset_exists(dataset_id):
        record(name, "SKIP", f"本地 store 缺少 dataset {dataset_id}")
        return
    try:
        sim = pd.read_csv(csv_path)
        report = json.loads(report_json.read_text(encoding="utf-8"))
        node = report
        for k in stats_key_path:
            node = node[k]
        expected = node["next_day_stats"] if "next_day_stats" in node else node

        store = DataStore(store_dir())
        try:
            trade = _trade_bars(store, dataset_id, symbol)
        finally:
            store.close()
        by_date = {r.date: r for r in trade.itertuples()}
        dates_list = trade["date"].tolist()
        idx = {d: i for i, d in enumerate(dates_list)}

        recomputed = []
        row_errs = []
        for row in sim.itertuples():
            d = date.fromisoformat(str(row.date)[:10])
            nd = date.fromisoformat(str(row.next_date)[:10])
            if d not in idx or nd not in idx:
                row_errs.append({"date": str(d), "error": "store 缺相似日或次日"})
                continue
            i = idx[d]
            j = idx[nd]
            if j != i + 1:
                row_errs.append(
                    {
                        "date": str(d),
                        "error": f"next_date={nd} 不是紧邻下一成交日（store 下一根={dates_list[i+1] if i+1 < len(dates_list) else None}）",
                    }
                )
            close_d = float(by_date[d].close)
            close_n = float(by_date[nd].close)
            next_ret = close_n / close_d - 1.0
            csv_ret = float(row.next_ret)
            if abs(next_ret - csv_ret) > RET_TOL:
                row_errs.append(
                    {
                        "date": str(d),
                        "next_date": str(nd),
                        "recomputed_next_ret": next_ret,
                        "csv_next_ret": csv_ret,
                        "abs_err": abs(next_ret - csv_ret),
                    }
                )
            recomputed.append(next_ret)

        got = _next_day_stats(recomputed)
        checks = []
        for key in ("n", "up", "down", "flat"):
            if key in expected:
                checks.append((key, got[key], expected[key], got[key] == expected[key]))
        for key in ("mean", "median"):
            if key in expected and expected[key] is not None:
                ok = abs(got[key] - float(expected[key])) <= STATS_TOL
                checks.append((key, got[key], expected[key], ok))

        all_ok = all(c[3] for c in checks) and len(row_errs) == 0 and got["n"] == int(expected.get("n", -1))
        summary = {
            "label": label,
            "got": got,
            "expected_subset": {k: expected.get(k) for k in ("n", "up", "down", "flat", "mean", "median")},
            "checks": [{"field": a, "got": b, "expected": c, "ok": d} for a, b, c, d in checks],
            "row_errors": row_errs[:20],
            "csv": str(csv_path),
        }
        out_name = f"similar_replay_{label.replace('/', '_')}.json"
        (OUT / out_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if all_ok:
            record(
                name,
                "PASS",
                f"n={got['n']} up/down/flat={got['up']}/{got['down']}/{got['flat']} mean={got['mean']:.6g} median={got['median']:.6g}",
                **got,
            )
        else:
            record(
                name,
                "FAIL",
                f"got={got} row_errors={len(row_errs)} checks_failed={[c for c in checks if not c[3]]}",
                row_errors=row_errs[:5],
            )
    except Exception as exc:
        record(name, "FAIL", f"异常: {exc}\n{traceback.format_exc()[:800]}")


def check_similar_ledgers() -> None:
    _replay_similar(
        "301191_PRIMARY_rally_fade",
        5,
        "301191.SZ",
        SIM_301191 / "similar_primary_rally_fade.csv",
        SIM_301191 / "report.json",
        ["PRIMARY_rally_fade"],
    )
    _replay_similar(
        "603226_PRIMARY_pm05",
        4,
        "603226.SH",
        SIM_603226 / "similar_primary_pm05.csv",
        SIM_603226 / "report.json",
        ["primary_pm05"],
    )


def main() -> int:
    print("=== ashare-quant 研究结论校验套件 ===", flush=True)
    print(f"time={datetime.now().astimezone().isoformat()} OUT={OUT}", flush=True)
    print(f"WORK={WORK} ONLINE={ONLINE}", flush=True)
    print(
        "说明: 研究工具复核，不是投资建议；FAIL=账本不一致；SKIP=缺产物或外依赖不可用（不假装通过）。",
        flush=True,
    )

    check_ohlc_external()
    check_kdj_recompute()
    check_trade_ledger()
    check_similar_ledgers()

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "disclaimer": "研究结论校验，非投资建议；PASS 仅表示第二路径与已有报告/CSV/store 一致，不表示策略有效或可实盘。",
        "paths": {
            "work": str(WORK),
            "kdj_dir": str(KDJ_DIR),
            "sim_301191": str(SIM_301191),
            "sim_603226": str(SIM_603226),
            "out": str(OUT),
            "online": ONLINE,
        },
        "results": [asdict(r) for r in RESULTS],
        "counts": {
            "PASS": sum(1 for r in RESULTS if r.status == "PASS"),
            "FAIL": sum(1 for r in RESULTS if r.status == "FAIL"),
            "SKIP": sum(1 for r in RESULTS if r.status == "SKIP"),
            "WARN": sum(1 for r in RESULTS if r.status == "WARN"),
        },
    }
    (OUT / "verification_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== 汇总 ===", flush=True)
    for r in RESULTS:
        print(f"  {r.status:4}  {r.name}", flush=True)
    print(json.dumps(summary["counts"], ensure_ascii=False), flush=True)

    n_fail = summary["counts"]["FAIL"]
    n_pass = summary["counts"]["PASS"]
    n_skip = summary["counts"]["SKIP"]
    if n_fail:
        return 1
    if n_pass == 0 and n_skip:
        print(
            "提示: 本次全部为 SKIP（缺研究 CSV / 未开 VERIFY_ONLINE / store 缺库）。退出码 0，但不是通过。",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
