"""把数据版本、参数、种子和代码版本钉在每一次回测上。"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ashare_quant import __version__
from ashare_quant.backtest.checker import audit_fills
from ashare_quant.backtest.engine import run_backtest
from ashare_quant.config import BacktestConfig
from ashare_quant.data.providers import load_fixture_bundle
from ashare_quant.data.store import DataStore, hash_files
from ashare_quant.factors import compute_factors
from ashare_quant.models import as_date, normalize_bars
from ashare_quant.paths import fixture_dir, repo_root, runs_dir, store_dir
from ashare_quant.portfolio import composite_scores
from ashare_quant.qlib_adapter import export_qlib_bundle, qlib_risk_analysis
from ashare_quant.report import equal_weight_benchmark, performance_metrics, render_report
from ashare_quant.universe import normalize_constituents


def git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if completed.returncode != 0:
        return "unknown"
    return completed.stdout.strip() or "unknown"


def prepare_dataset(store: DataStore, source: str = "fixture") -> object:
    if source != "fixture":
        raise ValueError("离线实验只接受 fixture。AKShare 请走 ingest 命令。")
    directory = fixture_dir()
    bundle = load_fixture_bundle(directory)
    files = [
        directory / name
        for name in ("bars.csv", "symbols.csv", "calendar.csv", "constituents.csv", "fundamentals.csv")
    ]
    return store.ingest(
        name="fixture-v1",
        source="fixture",
        bars=bundle.bars,
        symbols=bundle.symbols,
        calendar=bundle.calendar,
        constituents=bundle.constituents,
        fundamentals=bundle.fundamentals,
        note="合成夹具，不是真实行情",
        content_hash=hash_files(files),
    )


def run_research(
    dataset,
    config: BacktestConfig,
    *,
    store: DataStore | None = None,
    run_root: Path | None = None,
    export_qlib: bool = False,
) -> dict:
    bars = normalize_bars(dataset.bars)
    calendar = [as_date(day) for day in dataset.calendar]
    calendar = [day for day in calendar if day is not None]
    # 长日历用于财务滞后期；真正交易只发生在有行情的交易日。
    traded = set(bars["date"])
    window: list = []
    seen_days: set = set()
    for day in calendar:
        if day not in traded or day in seen_days:
            continue
        seen_days.add(day)
        window.append(day)
    if config.start is not None:
        window = [day for day in window if day >= config.start]
    if config.end is not None:
        window = [day for day in window if day <= config.end]
    factors = compute_factors(bars, dataset.fundamentals, calendar, config.fundamental_lag_sessions)
    scores = composite_scores(factors, bars, dataset.symbols, dataset.constituents, config)
    result = run_backtest(bars, dataset.symbols, window, config, scores=scores)
    violations = audit_fills(
        result["fills"],
        bars,
        dataset.symbols,
        participation_rate=config.participation_rate,
        fees=config.fees,
        fill_price=config.fill_price,
    )
    if violations:
        raise RuntimeError("回测成交未通过规则复核: " + "; ".join(violations[:8]))
    benchmark = equal_weight_benchmark(
        bars,
        normalize_constituents(dataset.constituents),
        dataset.symbols,
        config.index_code,
        window,
    )
    result["nav"] = result["nav"].copy()
    result["nav"]["benchmark_nav"] = benchmark.reindex(result["nav"]["date"]).to_numpy()
    bench_return = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1) if len(benchmark) > 1 else float("nan")
    metrics = performance_metrics(result["nav"], result["fills"], config)
    metrics["benchmark_return"] = bench_return
    returns = result["nav"]["nav"].pct_change().dropna()
    qlib_risk = qlib_risk_analysis(returns)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    root = Path(run_root) if run_root is not None else runs_dir()
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    data_note = ""
    if store is not None:
        try:
            row = store._conn.execute(
                "SELECT note FROM dataset_versions WHERE id = ?", (dataset.id,)
            ).fetchone()
            data_note = (row["note"] if row else "") or ""
        except Exception:
            data_note = ""
    meta = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "dataset_source": dataset.source,
        "dataset_hash": dataset.content_hash,
        "dataset_note": data_note,
        "code_version": __version__,
        "git_commit": git_commit(),
        "seed": config.seed,
        "strategy_name": config.strategy_name,
        "start": window[0].isoformat() if window else None,
        "end": window[-1].isoformat() if window else None,
        "params": config.to_dict(),
        "violations": violations,
        "qlib": qlib_risk,
    }
    if export_qlib:
        export_qlib_bundle(bars, dataset.symbols, window, run_dir / "qlib_data")
        meta["qlib_dir"] = str(run_dir / "qlib_data")
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "params.json").write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    result["nav"].to_csv(run_dir / "nav.csv", index=False)
    result["fills"].to_csv(run_dir / "fills.csv", index=False)
    result["rejects"].to_csv(run_dir / "rejects.csv", index=False)
    result["holdings"].to_csv(run_dir / "holdings.csv", index=False)
    factors.to_csv(run_dir / "factors.csv", index=False)
    report = render_report(meta=meta, metrics=metrics, config=config, rejects=result["rejects"], qlib_risk=qlib_risk)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    if store is not None:
        store.record_experiment(
            run_id=run_id,
            dataset_id=dataset.id,
            params_json=json.dumps(config.to_dict(), ensure_ascii=False),
            seed=config.seed,
            code_version=__version__,
            git_commit=meta["git_commit"],
            report_path=str(run_dir / "report.md"),
            metrics_json=json.dumps(metrics, ensure_ascii=False),
        )
    return {"run_dir": run_dir, "meta": meta, "metrics": metrics, "result": result, "factors": factors}


def run_from_dataset(
    dataset_id: int,
    config: BacktestConfig | None = None,
    store_root: Path | None = None,
    run_root: Path | None = None,
) -> dict:
    """只读本地库中的数据集做研究，不访问网络。"""
    store = DataStore(Path(store_root) if store_root is not None else store_dir())
    try:
        dataset = store.load(dataset_id)
        return run_research(dataset, config or BacktestConfig(), store=store, run_root=run_root, export_qlib=False)
    finally:
        store.close()


def run_demo(
    config: BacktestConfig | None = None,
    store_root: Path | None = None,
    run_root: Path | None = None,
) -> dict:
    store = DataStore(Path(store_root) if store_root is not None else store_dir())
    try:
        dataset = prepare_dataset(store)
        return run_research(dataset, config or BacktestConfig(), store=store, run_root=run_root, export_qlib=False)
    finally:
        store.close()


def list_runs(root: Path | None = None) -> list[Path]:
    directory = Path(root) if root is not None else runs_dir()
    if not directory.exists():
        return []
    runs = [path for path in directory.iterdir() if path.is_dir() and (path / "report.md").exists()]
    return sorted(runs, key=lambda path: path.stat().st_mtime, reverse=True)


def load_run(path: Path) -> dict:
    directory = Path(path)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    nav = pd.read_csv(directory / "nav.csv")
    fills = pd.read_csv(directory / "fills.csv")
    rejects = pd.read_csv(directory / "rejects.csv")
    report = (directory / "report.md").read_text(encoding="utf-8")
    return {"meta": meta, "metrics": metrics, "nav": nav, "fills": fills, "rejects": rejects, "report": report}
