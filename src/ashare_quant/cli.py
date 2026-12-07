"""命令行：生成夹具、离线演示、AKShare 入库。"""

from __future__ import annotations

import argparse
import json
from datetime import date

from ashare_quant.config import BacktestConfig, FeeConfig
from ashare_quant.data.providers import AkshareProvider
from ashare_quant.data.store import DataStore
from ashare_quant.experiment import run_demo
from ashare_quant.models import as_date
from ashare_quant.paths import fixture_dir, runs_dir, store_dir
from ashare_quant.sample_data import write_fixture_bundle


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
        start=as_date(args.start) if args.start else None,
        end=as_date(args.end) if args.end else None,
        fees=fees,
    )


def _add_backtest_args(parser: argparse.ArgumentParser) -> None:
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
    parser.add_argument("--start", default="")
    parser.add_argument("--end", default="")
    parser.add_argument("--commission-rate", type=float, default=0.00025)
    parser.add_argument("--commission-min", type=float, default=5.0)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.0005)
    parser.add_argument("--transfer-fee-rate", type=float, default=0.00001)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="A股日频量化研究。仅回测，不下单。")
    sub = parser.add_subparsers(dest="command", required=True)

    fixtures = sub.add_parser("build-fixtures", help="重写合成夹具")
    fixtures.add_argument("--seed", type=int, default=42)

    demo = sub.add_parser("demo", help="用夹具跑通选股、回测和报告")
    _add_backtest_args(demo)

    ingest = sub.add_parser("ingest", help="把夹具或 AKShare 行情写入本地库")
    ingest.add_argument("--source", choices=["fixture", "akshare"], required=True)
    ingest.add_argument("--symbols", default="", help="逗号分隔，例如 000001.SZ,510300.SH")
    ingest.add_argument("--start", default="2024-01-01")
    ingest.add_argument("--end", default="2024-03-29")
    ingest.add_argument("--index-code", default="")
    ingest.add_argument("--no-fundamentals", action="store_true")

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
    if args.command == "ingest":
        store = DataStore(store_dir())
        try:
            if args.source == "fixture":
                from ashare_quant.experiment import prepare_dataset

                dataset = prepare_dataset(store)
            else:
                symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
                if not symbols:
                    raise SystemExit("AKShare 入库需要 --symbols")
                provider = AkshareProvider()
                bundle = provider.fetch(
                    symbols,
                    as_date(args.start) or date(2024, 1, 1),
                    as_date(args.end) or date(2024, 3, 29),
                    index_code=args.index_code or None,
                    with_fundamentals=not args.no_fundamentals,
                )
                warnings = bundle.bars.attrs.get("warnings") or []
                if warnings:
                    print("部分字段跳过:")
                    for item in warnings:
                        print(" -", item)
                if args.index_code:
                    print("成分股按抓取日快照入库，不会回填历史。正式研究请自备时点成分表。")
                dataset = store.ingest(
                    name=f"akshare-{args.start}-{args.end}",
                    source="akshare",
                    bars=bundle.bars,
                    symbols=bundle.symbols,
                    calendar=bundle.calendar,
                    constituents=bundle.constituents,
                    fundamentals=bundle.fundamentals,
                    note="AKShare 研究抓取，不是商业授权数据",
                )
            print(json.dumps({"dataset_id": dataset.id, "hash": dataset.content_hash, "source": dataset.source}, ensure_ascii=False))
        finally:
            store.close()
        return
    raise SystemExit(f"未知命令 {args.command}")


if __name__ == "__main__":
    main()
