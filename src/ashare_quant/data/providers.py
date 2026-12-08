"""与供应商无关的行情接口。AKShare 只是其中一个实现，夹具用于离线测试。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ashare_quant.models import BAR_COLUMNS, as_date, limit_price, round_tick
from ashare_quant.paths import fixture_dir


class MarketDataClient(Protocol):
    def stock_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame: ...

    def etf_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame: ...

    def trade_calendar(self) -> pd.DataFrame: ...

    def index_constituents(self, index_code: str) -> pd.DataFrame: ...

    def finance(self, symbol: str) -> pd.DataFrame: ...


def infer_asset_type(symbol: str) -> str:
    code = symbol.split(".")[0]
    if code.startswith(("51", "56", "58", "15", "16", "18")):
        return "etf"
    return "stock"


def to_exchange_symbol(code: str, exchange: str | None = None) -> str:
    text = str(code).strip().upper()
    if text.endswith((".SH", ".SZ", ".BJ")):
        return text
    digits = text.zfill(6)
    label = (exchange or "").upper()
    if "上海" in (exchange or "") or label in {"SH", "SSE", "XSHG"}:
        return f"{digits}.SH"
    if "深圳" in (exchange or "") or label in {"SZ", "SZSE", "XSHE"}:
        return f"{digits}.SZ"
    if "北京" in (exchange or "") or label in {"BJ", "BSE"}:
        return f"{digits}.BJ"
    if digits.startswith(("8", "4", "92")):
        return f"{digits}.BJ"
    if digits.startswith(("6", "5", "9")):
        return f"{digits}.SH"
    return f"{digits}.SZ"


def board_rules(symbol: str, asset_type: str) -> tuple[int, float]:
    """没有时点 ST 资料时，只按代码前缀给板块涨跌幅。ST 的 5% 必须另附 PIT 表。"""
    code = symbol.split(".")[0]
    if asset_type == "etf":
        return 100, 0.10
    if code.startswith(("688", "689")):
        return 200, 0.20
    if code.startswith(("300", "301")):
        return 100, 0.20
    if symbol.endswith(".BJ") or code.startswith(("8", "4", "92")):
        return 100, 0.30
    return 100, 0.10


def volume_to_shares(volume: pd.Series, amount: pd.Series, price: pd.Series) -> tuple[pd.Series, str]:
    """东方财富日线的成交量经常是“手”。用成交额 / (量 * 价格) 判断要不要乘 100。"""
    typical = pd.to_numeric(price, errors="coerce").replace(0, np.nan)
    lots = pd.to_numeric(volume, errors="coerce").replace(0, np.nan)
    turnover = pd.to_numeric(amount, errors="coerce")
    ratio = (turnover / (lots * typical)).replace([np.inf, -np.inf], np.nan).median(skipna=True)
    if ratio is None or not np.isfinite(ratio):
        return pd.to_numeric(volume, errors="coerce").fillna(0), "unknown"
    if float(ratio) >= 50:
        return pd.to_numeric(volume, errors="coerce").fillna(0) * 100, "lot"
    return pd.to_numeric(volume, errors="coerce").fillna(0), "share"


def map_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
    }
    frame = raw.rename(columns=rename).copy()
    for column in ("date", "open", "high", "low", "close", "volume", "amount"):
        if column not in frame.columns:
            raise ValueError(f"行情缺少列 {column}，实际列: {list(raw.columns)}")
    frame["date"] = frame["date"].map(as_date)
    for column in ("open", "high", "low", "close", "volume", "amount"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    shares, unit = volume_to_shares(frame["volume"], frame["amount"], frame["close"])
    frame["volume"] = shares
    frame.attrs["volume_unit"] = unit
    return frame


def snapshot_constituents(symbols: list[str], index_code: str, fetch_date: date) -> pd.DataFrame:
    """当前成分快照只从抓取日起生效，绝不回填到历史日期。"""
    rows = [
        {"index_code": index_code, "symbol": symbol, "in_date": fetch_date, "out_date": None}
        for symbol in symbols
    ]
    return pd.DataFrame(rows, columns=["index_code", "symbol", "in_date", "out_date"])


def map_constituent_snapshot(raw: pd.DataFrame, index_code: str, fetch_date: date) -> pd.DataFrame:
    if raw is None or raw.empty:
        return snapshot_constituents([], index_code, fetch_date)
    code_col = _pick(raw, "成分券代码", "品种代码", "code", "symbol")
    if code_col is None:
        raise ValueError(f"成分表无法识别代码列，实际列: {list(raw.columns)}")
    exchange_col = _pick(raw, "交易所", "exchange")
    symbols = []
    for record in raw.to_dict("records"):
        exchange = None if exchange_col is None else record.get(exchange_col)
        symbols.append(to_exchange_symbol(record[code_col], exchange))
    file_date = None
    date_col = _pick(raw, "日期", "date")
    if date_col is not None:
        file_date = as_date(raw[date_col].dropna().iloc[0]) if raw[date_col].dropna().shape[0] else None
    asof = file_date or fetch_date
    return snapshot_constituents(symbols, index_code, asof)


def map_finance_indicators(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    columns = ["symbol", "report_period", "announce_date", "bps"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=columns)
    report_col = _pick(raw, "REPORT_DATE", "报告期", "report_date", "报告日期")
    bps_col = _pick(raw, "BPS", "每股净资产", "BVPS")
    if report_col is None or bps_col is None:
        raise ValueError(f"{symbol} 财务字段无法识别，实际列: {list(raw.columns)}")
    announce_col = _pick(raw, "NOTICE_DATE", "ANN_DATE", "公告日期", "最新公告日期")
    frame = pd.DataFrame(
        {
            "symbol": symbol,
            "report_period": raw[report_col].map(as_date),
            "announce_date": raw[announce_col].map(as_date) if announce_col else None,
            "bps": pd.to_numeric(raw[bps_col], errors="coerce"),
        }
    )
    return frame.dropna(subset=["report_period", "bps"]).reset_index(drop=True)


def _pick(frame: pd.DataFrame, *names: str) -> str | None:
    lookup = {str(column).lower(): column for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return name
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def densify_bars(bars: pd.DataFrame, calendar: list[date], symbols: pd.DataFrame) -> pd.DataFrame:
    """把交易日历上缺失的日子补成停牌行，避免静默丢掉停牌日。"""
    if bars.empty:
        return bars
    pieces: list[pd.DataFrame] = []
    meta = symbols.set_index("symbol")
    for symbol, group in bars.groupby("symbol"):
        group = group.sort_values("date")
        info = meta.loc[symbol] if symbol in meta.index else None
        list_date = as_date(info["list_date"]) if info is not None else group["date"].iloc[0]
        delist_date = as_date(info["delist_date"]) if info is not None and "delist_date" in info else None
        allowed = [
            day
            for day in calendar
            if (list_date is None or day >= list_date) and (delist_date is None or day < delist_date)
        ]
        indexed = group.drop_duplicates("date").set_index("date")
        rows = []
        last = None
        for day in allowed:
            if day in indexed.index and not bool(indexed.loc[day, "is_suspended"]):
                record = indexed.loc[day].to_dict()
                record["date"] = day
                record["symbol"] = symbol
                rows.append(record)
                last = record
                continue
            if last is None:
                continue
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "open": last["close"],
                    "high": last["close"],
                    "low": last["close"],
                    "close": last["close"],
                    "volume": 0.0,
                    "amount": 0.0,
                    "adj_factor": last["adj_factor"],
                    "limit_up": last["limit_up"],
                    "limit_down": last["limit_down"],
                    "is_suspended": True,
                    "split_ratio": 1.0,
                }
            )
        if rows:
            pieces.append(pd.DataFrame(rows))
    if not pieces:
        return pd.DataFrame(columns=BAR_COLUMNS)
    return pd.concat(pieces, ignore_index=True)[BAR_COLUMNS]


def apply_limits(bars: pd.DataFrame, symbols: pd.DataFrame) -> pd.DataFrame:
    limit_map = {
        str(row["symbol"]): float(row["limit_pct"])
        for row in symbols.to_dict("records")
        if row.get("limit_pct") not in (None, "") and not _isna(row.get("limit_pct"))
    }
    frames = []
    for symbol, group in bars.groupby("symbol"):
        group = group.sort_values("date").copy()
        pct = limit_map.get(str(symbol))
        prev_close = None
        prev_factor = None
        ups = []
        downs = []
        for record in group.to_dict("records"):
            suspended = bool(record["is_suspended"])
            factor = _positive_factor(record.get("adj_factor"))
            if pct is None or prev_close is None or suspended:
                ups.append(record.get("limit_up"))
                downs.append(record.get("limit_down"))
            else:
                reference = prev_close
                if prev_factor and abs(factor - prev_factor) / prev_factor > 1e-8:
                    reference = round_tick(prev_close * prev_factor / factor)
                ups.append(limit_price(float(reference), pct))
                downs.append(limit_price(float(reference), -pct))
            if not suspended and float(record["close"]) > 0:
                prev_close = float(record["close"])
                prev_factor = factor
        group["limit_up"] = ups
        group["limit_down"] = downs
        frames.append(group)
    return pd.concat(frames, ignore_index=True) if frames else bars


def _positive_factor(value) -> float:
    try:
        factor = float(value)
    except (TypeError, ValueError):
        return 1.0
    if factor != factor or factor <= 0:
        return 1.0
    return factor


def _isna(value) -> bool:
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


@dataclass
class FixtureBundle:
    bars: pd.DataFrame
    symbols: pd.DataFrame
    calendar: list[date]
    constituents: pd.DataFrame
    fundamentals: pd.DataFrame


def load_fixture_bundle(root: Path | None = None) -> FixtureBundle:
    directory = Path(root) if root is not None else fixture_dir()
    symbols = pd.read_csv(directory / "symbols.csv")
    calendar_frame = pd.read_csv(directory / "calendar.csv")
    calendar = [as_date(value) for value in calendar_frame["trade_date"]]
    constituents = pd.read_csv(directory / "constituents.csv")
    fundamentals = pd.read_csv(directory / "fundamentals.csv")
    bars = pd.read_csv(directory / "bars.csv")
    return FixtureBundle(
        bars=bars,
        symbols=symbols,
        calendar=calendar,
        constituents=constituents,
        fundamentals=fundamentals,
    )


def _sina_symbol(code: str, exchange_hint: str | None = None) -> str:
    text = str(code).strip().lower()
    if text.startswith(("sh", "sz", "bj")) and len(text) >= 8:
        return text
    digits = "".join(ch for ch in text if ch.isdigit()).zfill(6)
    symbol = to_exchange_symbol(digits, exchange_hint)
    prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}[symbol.split(".")[-1]]
    return f"{prefix}{digits}"


def map_index_constituents_with_in_dates(raw: pd.DataFrame, index_code: str, fetch_date: date) -> pd.DataFrame:
    """用纳入日期作为 in_date。仍缺已调出成分，存在幸存者偏差。"""
    if raw is None or raw.empty:
        return snapshot_constituents([], index_code, fetch_date)
    code_col = _pick(raw, "品种代码", "成分券代码", "code", "symbol")
    if code_col is None:
        raise ValueError(f"成分表无法识别代码列，实际列: {list(raw.columns)}")
    exchange_col = _pick(raw, "交易所", "exchange")
    in_col = _pick(raw, "纳入日期", "in_date", "日期")
    rows = []
    for record in raw.to_dict("records"):
        exchange = None if exchange_col is None else record.get(exchange_col)
        symbol = to_exchange_symbol(record[code_col], exchange)
        in_date = as_date(record.get(in_col)) if in_col else None
        rows.append(
            {
                "index_code": index_code,
                "symbol": symbol,
                "in_date": in_date or fetch_date,
                "out_date": None,
            }
        )
    return pd.DataFrame(rows, columns=["index_code", "symbol", "in_date", "out_date"])


def map_dividend_splits(raw: pd.DataFrame) -> pd.DataFrame:
    """把历史分红送转映射成除权日 split_ratio。约定送转字段为每 10 股。"""
    columns = ["ex_date", "split_ratio", "cash_div"]
    if raw is None or raw.empty:
        return pd.DataFrame(columns=columns)
    ex_col = _pick(raw, "除权除息日", "ex_date")
    stock_col = _pick(raw, "送股", "送股比例")
    transfer_col = _pick(raw, "转增", "转增比例")
    cash_col = _pick(raw, "派息", "派息比例")
    status_col = _pick(raw, "进度", "status")
    if ex_col is None:
        return pd.DataFrame(columns=columns)
    rows = []
    for record in raw.to_dict("records"):
        if status_col is not None:
            status = str(record.get(status_col) or "")
            if status and ("实施" not in status) and ("已" not in status):
                continue
        ex_date = as_date(record.get(ex_col))
        if ex_date is None:
            continue
        bonus = float(record.get(stock_col) or 0) if stock_col else 0.0
        transfer = float(record.get(transfer_col) or 0) if transfer_col else 0.0
        cash = float(record.get(cash_col) or 0) if cash_col else 0.0
        split_ratio = 1.0 + (bonus + transfer) / 10.0
        rows.append({"ex_date": ex_date, "split_ratio": split_ratio, "cash_div": cash})
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows)
    return frame.groupby("ex_date", as_index=False).agg({"split_ratio": "prod", "cash_div": "sum"})


def apply_split_ratios(bars: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    if bars is None or bars.empty:
        return bars
    frame = bars.copy()
    frame["split_ratio"] = 1.0
    if splits is None or splits.empty:
        return frame
    lookup = {as_date(row["ex_date"]): float(row["split_ratio"]) for row in splits.to_dict("records")}
    frame["split_ratio"] = frame["date"].map(lambda day: lookup.get(as_date(day), 1.0))
    return frame


class AkshareClient:
    """优先走新浪/腾讯日线，避开东方财富 push2 限流；财务与部分字段仍可能走东财。"""

    def stock_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        ak = _ak()
        sina = _sina_symbol(code)
        errors: list[str] = []
        for label, call in (
            ("sina", lambda: ak.stock_zh_a_hist_sina(symbol=sina, period="daily", start_date=start, end_date=end, adjust=adjust or "")),
            ("tx", lambda: ak.stock_zh_a_hist_tx(symbol=sina, start_date=start, end_date=end, adjust=adjust or "")),
            ("em", lambda: ak.stock_zh_a_hist_em(symbol=code.split(".")[0] if "." in code else code, period="daily", start_date=start, end_date=end, adjust=adjust or "")),
        ):
            try:
                frame = call()
                if frame is not None and not frame.empty:
                    return frame
                errors.append(f"{label}:empty")
            except Exception as exc:  # 上游接口不稳，逐个降级
                errors.append(f"{label}:{exc}")
        raise RuntimeError("股票行情失败: " + " | ".join(errors))

    def etf_hist(self, code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
        ak = _ak()
        sina = _sina_symbol(code)
        errors: list[str] = []
        # 新浪 ETF 无复权参数，先取未复权再按需近似；东财可带 adjust。
        try:
            frame = ak.fund_etf_hist_sina(symbol=sina)
            if frame is not None and not frame.empty:
                frame = frame.copy()
                frame["date"] = frame["date"].map(as_date)
                start_d = as_date(start)
                end_d = as_date(end)
                frame = frame[(frame["date"] >= start_d) & (frame["date"] <= end_d)]
                if adjust in {"hfq", "qfq"}:
                    # 无独立复权序列时返回空，让上层用未复权+因子1
                    return frame.iloc[0:0]
                if not frame.empty:
                    return frame
            errors.append("sina:empty")
        except Exception as exc:
            errors.append(f"sina:{exc}")
        try:
            digits = "".join(ch for ch in code if ch.isdigit()).zfill(6)
            frame = ak.fund_etf_hist_em(symbol=digits, period="daily", start_date=start, end_date=end, adjust=adjust or "")
            if frame is not None and not frame.empty:
                return frame
            errors.append("em:empty")
        except Exception as exc:
            errors.append(f"em:{exc}")
        raise RuntimeError("ETF 行情失败: " + " | ".join(errors))

    def trade_calendar(self) -> pd.DataFrame:
        return _ak().calendar_trade_date_hist_sina()

    def index_constituents(self, index_code: str) -> pd.DataFrame:
        ak = _ak()
        code = index_code.split(".")[0]
        errors: list[str] = []
        for label, call in (
            ("em_cons", lambda: ak.index_stock_cons(symbol=code)),
            ("csindex", lambda: ak.index_stock_cons_csindex(symbol=code)),
            ("sina", lambda: ak.index_stock_cons_sina(symbol=code)),
        ):
            try:
                frame = call()
                if frame is not None and not frame.empty:
                    return frame
                errors.append(f"{label}:empty")
            except Exception as exc:
                errors.append(f"{label}:{exc}")
        raise RuntimeError("成分股失败: " + " | ".join(errors))

    def finance(self, symbol: str) -> pd.DataFrame:
        ak = _ak()
        errors: list[str] = []
        try:
            return ak.stock_financial_analysis_indicator_em(symbol=symbol)
        except Exception as exc:
            errors.append(f"em:{exc}")
        try:
            digits = symbol.split(".")[0]
            return ak.stock_financial_analysis_indicator(symbol=digits)
        except Exception as exc:
            errors.append(f"ths:{exc}")
        raise RuntimeError("财务失败: " + " | ".join(errors))

    def dividend_splits(self, symbol: str) -> pd.DataFrame:
        ak = _ak()
        digits = symbol.split(".")[0]
        return ak.stock_history_dividend_detail(symbol=digits, indicator="分红")


def _ak():
    try:
        import akshare as ak
    except ImportError as exc:
        raise RuntimeError("未安装 akshare。请执行 pip install -e '.[ingest]'") from exc
    return ak


class AkshareProvider:
    """AKShare 接入。它不是商业数据许可证，只适合研究抓取。日线优先新浪/腾讯；成分尽量保留纳入日期，但仍缺调出样本。"""

    def __init__(self, client: MarketDataClient | None = None):
        self.client = client or AkshareClient()

    def fetch(
        self,
        symbols: list[str],
        start: date,
        end: date,
        index_code: str | None = None,
        fetch_date: date | None = None,
        with_fundamentals: bool = True,
        with_splits: bool = True,
        progress: bool = True,
    ) -> FixtureBundle:
        import socket

        old_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(45)
        try:
            return self._fetch_impl(
                symbols,
                start,
                end,
                index_code=index_code,
                fetch_date=fetch_date,
                with_fundamentals=with_fundamentals,
                with_splits=with_splits,
                progress=progress,
            )
        finally:
            socket.setdefaulttimeout(old_timeout)

    def _fetch_impl(
        self,
        symbols: list[str],
        start: date,
        end: date,
        index_code: str | None = None,
        fetch_date: date | None = None,
        with_fundamentals: bool = True,
        with_splits: bool = True,
        progress: bool = True,
    ) -> FixtureBundle:
        fetch_date = fetch_date or end
        # 空字符串和纯空白都不是指数代码，单票入库不会在这里补沪深300成分。
        index_code = str(index_code).strip() if index_code is not None else ""
        index_code = index_code or None
        calendar_raw = self.client.trade_calendar()
        date_col = "trade_date" if "trade_date" in calendar_raw.columns else calendar_raw.columns[0]
        calendar = [
            day
            for day in (as_date(value) for value in calendar_raw[date_col])
            if day is not None and start <= day <= end
        ]
        if not calendar:
            raise RuntimeError("交易日历在所选区间内为空")
        symbol_rows = []
        bar_parts = []
        fund_parts = []
        errors = []
        start_text = start.strftime("%Y%m%d")
        end_text = end.strftime("%Y%m%d")
        total = len(symbols)
        for index, symbol in enumerate(symbols, start=1):
            if progress:
                print(f"[{index}/{total}] {symbol}", flush=True)
            try:
                asset_type = infer_asset_type(symbol)
                lot_size, limit_pct = board_rules(symbol, asset_type)
                code = symbol.split(".")[0]
                raw = self.client.etf_hist(code, start_text, end_text, "") if asset_type == "etf" else self.client.stock_hist(code, start_text, end_text, "")
                hfq = self.client.etf_hist(code, start_text, end_text, "hfq") if asset_type == "etf" else self.client.stock_hist(code, start_text, end_text, "hfq")
                if raw is None or raw.empty:
                    raise RuntimeError("空行情")
                mapped = map_ohlcv(raw)
                hfq_mapped = map_ohlcv(hfq) if hfq is not None and not hfq.empty else pd.DataFrame()
                factor = _adj_factor(mapped, hfq_mapped)
                mapped["symbol"] = symbol
                mapped["adj_factor"] = factor
                mapped["is_suspended"] = False
                mapped["split_ratio"] = 1.0
                mapped["limit_up"] = pd.NA
                mapped["limit_down"] = pd.NA
                if with_splits and asset_type == "stock" and hasattr(self.client, "dividend_splits"):
                    try:
                        splits = map_dividend_splits(self.client.dividend_splits(symbol))
                        mapped = apply_split_ratios(mapped, splits)
                    except Exception as exc:
                        errors.append(f"{symbol} 公司行为跳过: {exc}")
                bar_parts.append(mapped)
                symbol_rows.append(
                    {
                        "symbol": symbol,
                        "name": symbol,
                        "asset_type": asset_type,
                        "exchange": symbol.split(".")[-1],
                        "list_date": mapped["date"].min().isoformat(),
                        "delist_date": "",
                        "lot_size": lot_size,
                        "limit_pct": limit_pct,
                        "is_st": 0,
                    }
                )
                if with_fundamentals and asset_type == "stock":
                    try:
                        fund_parts.append(map_finance_indicators(self.client.finance(symbol), symbol))
                    except Exception as exc:  # 财务接口字段经常变动，行情仍可用
                        errors.append(f"{symbol} 财务跳过: {exc}")
            except Exception as exc:
                errors.append(f"{symbol} 行情失败: {exc}")
        if not bar_parts:
            detail = "；".join(errors) or "没有返回行情"
            raise RuntimeError(f"AKShare 没有抓到任何证券。{detail}")
        symbol_frame = pd.DataFrame(symbol_rows)
        bars = pd.concat(bar_parts, ignore_index=True)
        bars = apply_limits(bars[BAR_COLUMNS], symbol_frame)
        bars = densify_bars(bars, calendar, symbol_frame)
        constituents = pd.DataFrame(columns=["index_code", "symbol", "in_date", "out_date"])
        # 只有调用方显式给了指数代码才拉成分。单票路径不会在这里补 000300.SH。
        if index_code:
            raw_cons = self.client.index_constituents(index_code)
            if _pick(raw_cons, "纳入日期", "in_date") is not None:
                constituents = map_index_constituents_with_in_dates(raw_cons, index_code, fetch_date)
                errors.append(
                    "成分股使用当前样本的纳入日期作为 in_date；已调出成分不会出现，存在幸存者偏差。"
                )
            else:
                constituents = map_constituent_snapshot(raw_cons, index_code, fetch_date)
                errors.append("成分股按抓取日快照入库，不会回填历史。")
        fundamentals = pd.concat(fund_parts, ignore_index=True) if fund_parts else pd.DataFrame(
            columns=["symbol", "report_period", "announce_date", "bps"]
        )
        bundle = FixtureBundle(
            bars=bars,
            symbols=symbol_frame,
            calendar=calendar,
            constituents=constituents,
            fundamentals=fundamentals,
        )
        bundle.bars.attrs["warnings"] = errors
        return bundle


def _adj_factor(raw: pd.DataFrame, hfq: pd.DataFrame) -> pd.Series:
    if hfq.empty:
        return pd.Series(1.0, index=raw.index)
    right = hfq[["date", "close"]].rename(columns={"close": "hfq_close"})
    merged = raw[["date", "close"]].merge(right, on="date", how="left")
    factor = merged["hfq_close"] / merged["close"].replace(0, np.nan)
    return factor.fillna(1.0).to_numpy()
