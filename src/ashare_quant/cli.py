"""命令行：生成夹具、离线演示、真实行情入库、单票研究、本地回测。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date

from ashare_quant.config import BacktestConfig, FeeConfig
from ashare_quant.data.daily_refresh import DAILY_REFRESH_DEFAULT_WORKERS, run_daily_refresh
from ashare_quant.data.providers import (
    A_SHARE_UNIVERSE_NOTE,
    ST_SNAPSHOT_NOTE,
    AkshareClient,
    AkshareProvider,
    to_exchange_symbol,
)
from ashare_quant.data.store import DataStore
from ashare_quant.experiment import run_demo, run_from_dataset
from ashare_quant.models import as_date
from ashare_quant.paths import fixture_dir, runs_dir, store_dir
from ashare_quant.research.service import add_research_parser, run_research_command
from ashare_quant.sample_data import write_fixture_bundle


def resolve_ingest_index_code(index_code: str | None, universe: str | None) -> str | None:
    """单票入库不附带指数成分快照。

    只有显式传入 index_code，或 ``universe=hs300`` 且没写代码时，才返回指数代码。
    空字符串和空白都视为不拉成分，避免把沪深300当前样本写进单票数据集。
    """
    code = "" if index_code is None else str(index_code).strip()
    if code:
        return code
    if (universe or "").strip() == "hs300":
        return "000300.SH"
    return None


DATA_LIMITATIONS_NOTE = (
    "研究抓取，非商业授权。"
    "成分保留当前样本纳入日期，缺已调出股票（幸存者偏差）；"
    "is_st 只是入库时的风险警示板快照，没有时点 ST 历史，也不改写涨跌停；"
    "退市后按最后收盘价冻结可能低估损失；"
    "公司行为来自公开分红送转表，缺表时 split_ratio=1；"
    "交易日历来自新浪。"
    "股票日线按新浪、腾讯、东财依次尝试；空表、缺列、收盘无效或腾讯成交量单位无法识别时不用该源。"
    "腾讯未复权「手」×100 为股、「万元」×10000 为元，已经是股和元的不再乘；后复权不再按收盘判断单位。"
    "并行时新浪、腾讯、东财各自限速；429、空表和瞬时网络错误在同一源最多尝试 3 次（含第一次）后再降级。"
    "风险警示板只在开始时请求一次，不进并行池。"
)


def _build_config(args: argparse.Namespace) -> BacktestConfig:
    fees = FeeConfig(
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_tax_rate=args.stamp_tax_rate,
        transfer_fee_rate=args.transfer_fee_rate,
    )
    return BacktestConfig(
        initial_cash=args.cash,
        top_n=args.top_n,
        gross_exposure=args.gross,
        max_weight=args.max_weight,
        max_one_way_turnover=args.max_turnover,
        rebalance_every=args.rebalance_every,
        participation_rate=args.participation,
        fill_price=args.fill_price,
        seed=args.seed,
        index_code=args.index_code,
        fundamental_lag_sessions=args.fundamental_lag,
        start=as_date(args.start) if getattr(args, "start", "") else None,
        end=as_date(args.end) if getattr(args, "end", "") else None,
        fees=fees,
    )


def _add_backtest_args(parser: argparse.ArgumentParser, *, with_window: bool = True) -> None:
    parser.add_argument("--cash", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--gross", type=float, default=0.95)
    parser.add_argument("--max-weight", type=float, default=0.25)
    parser.add_argument("--max-turnover", type=float, default=0.5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--participation", type=float, default=0.1)
    parser.add_argument("--fill-price", default="next_open", choices=["next_open", "next_close", "next_vwap"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--index-code", default="000300.SH")
    parser.add_argument("--fundamental-lag", type=int, default=60)
    if with_window:
        parser.add_argument("--start", default="")
        parser.add_argument("--end", default="")
    parser.add_argument("--commission-rate", type=float, default=0.00025)
    parser.add_argument("--commission-min", type=float, default=5.0)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.0005)
    parser.add_argument("--transfer-fee-rate", type=float, default=0.00001)


def _resolve_symbols(args: argparse.Namespace, provider: AkshareProvider) -> list[str]:
    symbols = [item.strip() for item in (args.symbols or "").split(",") if item.strip()]
    if args.universe == "hs300":
        raw = provider.client.index_constituents("000300.SH")
        from ashare_quant.data.providers import map_index_constituents_with_in_dates, map_constituent_snapshot, _pick

        if _pick(raw, "纳入日期", "in_date") is not None:
            cons = map_index_constituents_with_in_dates(raw, "000300.SH", as_date(args.end) or date.today())
        else:
            cons = map_constituent_snapshot(raw, "000300.SH", as_date(args.end) or date.today())
        symbols.extend(str(item) for item in cons["symbol"].tolist())
    if args.universe == "all":
        frame = provider.list_a_share_universe(include_bj=bool(getattr(args, "include_bj", False)))
        names = dict(getattr(provider, "_universe_names", {}) or {})
        for record in frame.to_dict("records"):
            symbol = str(record["symbol"])
            names[symbol] = str(record.get("name") or symbol)
            symbols.append(symbol)
        provider._universe_names = names
    if args.etfs:
        symbols.extend(item.strip() for item in args.etfs.split(",") if item.strip())
    # normalize + dedupe
    normalized = []
    seen = set()
    for symbol in symbols:
        item = to_exchange_symbol(symbol)
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized


def ingest_qps_overrides(args: argparse.Namespace) -> dict[str, float]:
    """CLI 上显式写出的每源 QPS。没写的源继续用客户端默认值。"""
    overrides: dict[str, float] = {}
    for source, attr, flag in (
        ("sina", "sina_qps", "--sina-qps"),
        ("tx", "tx_qps", "--tx-qps"),
        ("em", "em_qps", "--em-qps"),
    ):
        value = getattr(args, attr, None)
        if value is None:
            continue
        if float(value) <= 0:
            raise SystemExit(f"{flag} 必须大于 0")
        overrides[source] = float(value)
    return overrides


def apply_ingest_throttle(provider: AkshareProvider, args: argparse.Namespace) -> None:
    overrides = ingest_qps_overrides(args)
    client = getattr(provider, "client", None)
    if overrides and isinstance(client, AkshareClient):
        client.apply_qps(overrides)


def resolve_daily_refresh_request(args: argparse.Namespace) -> None:
    """日更只 upsert 已有数据集。没写宇宙时与 ``--universe all`` 相同。"""
    if getattr(args, "as_new_dataset", False):
        raise SystemExit("daily-refresh 写入已有数据集，不接受 --as-new-dataset")
    if not str(getattr(args, "asof", "") or "").strip():
        raise SystemExit("daily-refresh 需要 --asof YYYY-MM-DD")
    if int(getattr(args, "append_dataset_id", 0) or 0) <= 0:
        raise SystemExit("daily-refresh 需要 --append-dataset-id")
    if not str(args.symbols or "").strip() and not str(args.universe or "").strip():
        args.universe = "all"


def resolve_daily_refresh_workers(workers: int, *, explicit: bool) -> tuple[int, str]:
    """显式 ``--workers`` 照用（含 1=串行）。省略时日更用 8，去打满已有分源限速。

    full 入库不走这里，省略 ``--workers`` 时仍是 1。
    """
    count = int(workers)
    if count < 1:
        raise SystemExit("--workers 必须 >= 1")
    if explicit:
        return count, "cli"
    return DAILY_REFRESH_DEFAULT_WORKERS, "daily-refresh-default"


def _workers_flag_explicit(argv: list[str] | None) -> bool:
    source = sys.argv[1:] if argv is None else argv
    return "--workers" in source


def _run_daily_refresh_command(args: argparse.Namespace, argv: list[str] | None) -> None:
    resolve_daily_refresh_request(args)
    if args.source != "akshare":
        raise SystemExit("daily-refresh 的线上降级走 akshare；--source 请用 akshare")
    workers, workers_source = resolve_daily_refresh_workers(
        int(args.workers), explicit=_workers_flag_explicit(argv)
    )
    provider = AkshareProvider()
    apply_ingest_throttle(provider, args)
    symbols = _resolve_symbols(args, provider)
    if not symbols:
        raise SystemExit("daily-refresh 没有证券。请传 --symbols，或让默认宇宙展开全部 A 股")
    asof = as_date(args.asof)
    if asof is None:
        raise SystemExit(f"无法解析 --asof {args.asof}")
    sample_size = 0 if args.no_cross_check else int(args.sample_size)
    if sample_size < 0:
        raise SystemExit("--sample-size 不能为负")
    if int(args.batch_size) < 1:
        raise SystemExit("--batch-size 必须 >= 1")
    store = DataStore(store_dir())
    try:
        try:
            report = run_daily_refresh(
                store,
                dataset_id=int(args.append_dataset_id),
                asof=asof,
                symbols=symbols,
                provider=provider,
                workers=workers,
                workers_source=workers_source,
                batch_size=int(args.batch_size),
                sample_size=sample_size,
                vipdoc=args.vipdoc or None,
                report_dir=runs_dir(),
                enable_tdx=sample_size > 0,
                progress=True,
            )
        except KeyError as exc:
            raise SystemExit(str(exc)) from exc
    finally:
        store.close()
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器（供 main 与单测共用）。"""
    parser = argparse.ArgumentParser(description="A股日频量化研究。仅回测，不下单。")
    sub = parser.add_subparsers(dest="command", required=True)

    fixtures = sub.add_parser("build-fixtures", help="重写合成夹具")
    fixtures.add_argument("--seed", type=int, default=42)

    demo = sub.add_parser("demo", help="用夹具跑通选股、回测和报告")
    _add_backtest_args(demo)

    ingest = sub.add_parser("ingest", help="把夹具或真实行情写入本地库（研究只读本地）")
    ingest.add_argument("--source", choices=["fixture", "akshare"], required=True)
    ingest.add_argument("--symbols", default="", help="逗号分隔，例如 000001.SZ,510300.SH")
    ingest.add_argument(
        "--universe",
        default="",
        choices=["", "hs300", "all"],
        help="hs300=沪深300当前成分；all=全部A股（当前在市股票，不含ETF、不含退市，默认不含北交所）",
    )
    ingest.add_argument(
        "--include-bj",
        action="store_true",
        help="与 --universe all 合用时保留北交所 .BJ；默认排除",
    )
    ingest.add_argument(
        "--etfs",
        default="",
        help="额外 ETF，逗号分隔；默认空。不会在仅 --symbols / --append-dataset-id 时静默附带 ETF",
    )
    ingest.add_argument("--start", default="2024-01-01")
    ingest.add_argument("--end", default="2024-06-28")
    ingest.add_argument(
        "--index-code",
        default="",
        help="成分指数代码；默认空（单票不拉成分快照）。研究沪深300时请显式传 000300.SH；--universe hs300 时若省略则自动用 000300.SH",
    )
    ingest.add_argument("--no-fundamentals", action="store_true")
    ingest.add_argument("--no-splits", action="store_true", help="跳过分红送转表，加快抓取；split_ratio 默认为 1")
    ingest.add_argument("--append-dataset-id", type=int, default=0, help="增量合并到已有数据集，只补缺失区间")
    ingest.add_argument(
        "--as-new-dataset",
        action="store_true",
        help="即使给了 --append-dataset-id 也写入新 dataset id（保留原数据集不改 hash）",
    )
    ingest.add_argument("--name", default="", help="新数据集名称")
    ingest.add_argument(
        "--mode",
        choices=["full", "daily-refresh"],
        default="full",
        help="full=现有入库。daily-refresh=只补 --asof 当日以及 store 认定的缺口，不重拉已覆盖历史",
    )
    ingest.add_argument("--asof", default="", help="daily-refresh 的交易日，YYYY-MM-DD")
    ingest.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="daily-refresh 每批 store.extend 的证券数，边抓边落盘",
    )
    ingest.add_argument(
        "--sample-size",
        type=int,
        default=20,
        help="daily-refresh 用腾讯/新浪（可选 tdxdata）抽样核对 asof OHLC 的只数。失败不阻断入库",
    )
    ingest.add_argument(
        "--no-cross-check",
        action="store_true",
        help="daily-refresh 跳过抽样核对",
    )
    ingest.add_argument(
        "--vipdoc",
        default="",
        help="通达信 vipdoc 目录。默认读环境变量 ASHARE_TDX_VIPDOC；没有则 daily_refresh_degraded=no_vipdoc 并走线上",
    )
    ingest.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "并行抓取线程数。full 模式默认 1，与原先逐票串行一致。"
            "daily-refresh 省略本参数时用 8，以打满新浪/腾讯/东财限速；显式传入（含 1）则照用"
        ),
    )
    ingest.add_argument("--sina-qps", type=float, default=None, help="新浪日线限速，默认约 10 次/秒")
    ingest.add_argument("--tx-qps", type=float, default=None, help="腾讯日线限速，默认约 10 次/秒")
    ingest.add_argument("--em-qps", type=float, default=None, help="东财日线限速，默认约 8 次/秒。不作用于 ST 风险警示板")

    datasets = sub.add_parser("datasets", help="列出本地已入库数据集")

    backtest = sub.add_parser("backtest", help="只读本地数据集做选股回测，不访问网络")
    backtest.add_argument("--dataset-id", type=int, required=True)
    _add_backtest_args(backtest)
    add_research_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "build-fixtures":
        write_fixture_bundle(fixture_dir(), seed=args.seed)
        print(f"已写入夹具: {fixture_dir()}")
        return
    if args.command == "demo":
        outcome = run_demo(_build_config(args), store_root=store_dir(), run_root=runs_dir())
        metrics = outcome["metrics"]
        print("演示回测完成。这是研究流水线检查，不是收益承诺。")
        print(f"报告: {outcome['run_dir'] / 'report.md'}")
        print(
            "累计收益 {total:.2%}，最大回撤 {dd:.2%}，费用 {cost:.2f} 元，成交 {fills} 笔。".format(
                total=metrics["total_return"],
                dd=metrics["max_drawdown"],
                cost=metrics["total_cost"],
                fills=metrics["n_fills"],
            )
        )
        print(f"数据哈希: {outcome['meta']['dataset_hash']}")
        print(f"种子: {outcome['meta']['seed']}")
        return
    if args.command == "datasets":
        store = DataStore(store_dir())
        try:
            rows = []
            for item in store.list_datasets():
                cov = store.coverage(int(item["id"]))
                rows.append({**item, **{k: cov[k] for k in ("n_symbols", "n_bars", "start", "end")}})
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        finally:
            store.close()
        return
    if args.command == "backtest":
        config = _build_config(args)
        outcome = run_from_dataset(args.dataset_id, config, store_root=store_dir(), run_root=runs_dir())
        metrics = outcome["metrics"]
        print("本地数据集回测完成。真实行情结果不是收益承诺，不构成投资建议。")
        print(f"报告: {outcome['run_dir'] / 'report.md'}")
        print(
            "累计收益 {total:.2%}，最大回撤 {dd:.2%}，费用 {cost:.2f} 元，成交 {fills} 笔。".format(
                total=metrics["total_return"],
                dd=metrics["max_drawdown"],
                cost=metrics["total_cost"],
                fills=metrics["n_fills"],
            )
        )
        print(
            json.dumps(
                {
                    "dataset_id": outcome["meta"]["dataset_id"],
                    "dataset_source": outcome["meta"]["dataset_source"],
                    "start": outcome["meta"]["start"],
                    "end": outcome["meta"]["end"],
                    "run_dir": str(outcome["run_dir"]),
                },
                ensure_ascii=False,
            )
        )
        return
    if args.command == "ingest" and getattr(args, "mode", "full") == "daily-refresh":
        _run_daily_refresh_command(args, argv)
        return
    if args.command == "ingest":
        store = DataStore(store_dir())
        try:
            if args.source == "fixture":
                from ashare_quant.experiment import prepare_dataset

                dataset = prepare_dataset(store)
                manifest_path = store.write_manifest(dataset.id)
                print(json.dumps({"dataset_id": dataset.id, "hash": dataset.content_hash, "source": dataset.source, "manifest": str(manifest_path)}, ensure_ascii=False))
                return

            provider = AkshareProvider()
            apply_ingest_throttle(provider, args)
            workers = int(args.workers)
            if workers < 1:
                raise SystemExit("--workers 必须 >= 1")
            start = as_date(args.start) or date(2024, 1, 1)
            end = as_date(args.end) or date(2024, 6, 28)
            append_id = int(args.append_dataset_id or 0)
            if getattr(args, "as_new_dataset", False):
                append_id = 0
            # 单票默认不拉成分；只有显式 --index-code 或 --universe hs300 才快照成分
            index_code = resolve_ingest_index_code(args.index_code, args.universe)
            symbols = _resolve_symbols(args, provider)
            name_map = getattr(provider, "_universe_names", None)
            if not symbols:
                raise SystemExit("AKShare 入库需要 --symbols 或 --universe")
            fetch_start, fetch_end = start, end
            if append_id:
                existing = store.load(append_id)
                have = set(existing.symbols["symbol"].astype(str))
                requested = set(symbols)
                new_symbols = sorted(requested - have)
                miss_start, miss_end = store.missing_range(append_id, start, end)
                if miss_start is None and not new_symbols and requested.issubset(have):
                    cov = store.coverage(append_id)
                    print(
                        json.dumps(
                            {
                                "dataset_id": append_id,
                                "status": "already_covered",
                                "coverage": cov,
                                "message": "本地已覆盖请求区间与证券，未访问网络",
                            },
                            ensure_ascii=False,
                        )
                    )
                    return
                if miss_start is None:
                    fetch_start, fetch_end = start, end
                    symbols = new_symbols or sorted(requested)
                    print(f"增量补证券 {len(symbols)} 只，区间 {fetch_start} .. {fetch_end}")
                else:
                    fetch_start, fetch_end = miss_start, miss_end
                    symbols = sorted(have | requested) if (args.symbols or args.universe) else sorted(have)
                    print(f"增量抓取日期 {fetch_start} 至 {fetch_end}，证券 {len(symbols)} 只")
                if fetch_end < fetch_start:
                    cov = store.coverage(append_id)
                    print(json.dumps({"dataset_id": append_id, "status": "already_covered", "coverage": cov}, ensure_ascii=False))
                    return

            print(f"准备抓取 {len(symbols)} 只证券，{fetch_start} .. {fetch_end}")
            print("股票日线：新浪 → 腾讯 → 东财。单位识别不了的腾讯结果会跳过，不写入库。")
            if workers > 1:
                print(
                    f"并行线程 {workers}。新浪/腾讯/东财各自限速；"
                    "同一源对一次日线请求最多尝试 3 次（含第一次），然后仍按新浪→腾讯→东财降级。"
                    "风险警示板只在开始时请求一次。"
                )
            if args.universe == "all":
                print(A_SHARE_UNIVERSE_NOTE)
            print(ST_SNAPSHOT_NOTE)
            t0 = time.time()
            try:
                bundle = provider.fetch(
                    symbols,
                    fetch_start,
                    fetch_end,
                    index_code=index_code or None,
                    with_fundamentals=not args.no_fundamentals,
                    with_splits=not args.no_splits,
                    name_map=name_map,
                    workers=workers,
                )
            except RuntimeError as exc:
                if append_id and "交易日历" in str(exc):
                    cov = store.coverage(append_id)
                    print(
                        json.dumps(
                            {
                                "dataset_id": append_id,
                                "status": "already_covered",
                                "coverage": cov,
                                "message": f"缺口无交易日，未写入: {exc}",
                            },
                            ensure_ascii=False,
                        )
                    )
                    return
                raise
            elapsed = round(time.time() - t0, 2)
            warnings = list(bundle.bars.attrs.get("warnings") or [])
            if warnings:
                print("部分字段跳过/数据限制:")
                for item in warnings:
                    print(" -", item)
            note = DATA_LIMITATIONS_NOTE + f" 抓取耗时 {elapsed}s。"
            if append_id:
                sym_list = sorted({str(s) for s in bundle.symbols["symbol"].astype(str).tolist()}) if len(bundle.symbols) else []
                audit = (
                    f" [append audit] range={fetch_start}..{fetch_end} "
                    f"symbols={','.join(sym_list[:20])}{'...' if len(sym_list) > 20 else ''} "
                    f"n_bars={len(bundle.bars)} etfs_arg={args.etfs!r} index_code={index_code!r}."
                )
                note = note + audit
                dataset = store.extend(
                    append_id,
                    bars=bundle.bars,
                    symbols=bundle.symbols,
                    calendar=bundle.calendar,
                    constituents=bundle.constituents,
                    fundamentals=bundle.fundamentals,
                    note=note,
                )
                mode = "incremental"
            else:
                name = args.name or f"akshare-{args.start}-{args.end}"
                dataset = store.ingest(
                    name=name,
                    source="akshare",
                    bars=bundle.bars,
                    symbols=bundle.symbols,
                    calendar=bundle.calendar,
                    constituents=bundle.constituents,
                    fundamentals=bundle.fundamentals,
                    note=note,
                )
                mode = "full"
            manifest_path = store.write_manifest(dataset.id)
            cov = store.coverage(dataset.id)
            print(
                json.dumps(
                    {
                        "dataset_id": dataset.id,
                        "hash": dataset.content_hash,
                        "source": dataset.source,
                        "mode": mode,
                        "fetch_elapsed_sec": elapsed,
                        "coverage": cov,
                        "manifest": str(manifest_path),
                        "index_code": index_code or None,
                        "etfs": args.etfs or "",
                    },
                    ensure_ascii=False,
                )
            )
        finally:
            store.close()
        return
    if args.command == "research":
        try:
            run_research_command(args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return

    raise SystemExit(f"未知命令 {args.command}")


if __name__ == "__main__":
    main()
