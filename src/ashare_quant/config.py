"""回测与费用参数。默认值是研究用保守假设，不是券商实价。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

from ashare_quant.models import as_date

FILL_PRICES = ("next_open", "next_close", "next_vwap")

# 说明性多因子权重，不是投资建议。波动和成交额取负号，表示偏好低波动、低成交额放大。
DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    "reversal_5": 0.30,
    "momentum_20": 0.20,
    "volatility_20": -0.25,
    "amount_ratio_20": -0.15,
    "book_to_price": 0.10,
}


@dataclass
class FeeConfig:
    """A 股费用。印花税默认只在股票卖出时收取，ETF 为 0。"""

    commission_rate: float = 0.00025
    commission_min: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001

    def validate(self) -> None:
        for name in ("commission_rate", "commission_min", "stamp_tax_rate", "transfer_fee_rate"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")


@dataclass
class BacktestConfig:
    initial_cash: float = 1_000_000.0
    top_n: int = 5
    gross_exposure: float = 0.95
    max_weight: float = 0.25
    max_one_way_turnover: float = 0.5
    rebalance_every: int = 5
    participation_rate: float = 0.10
    fill_price: str = "next_open"
    slippage_bps: float = 0.0
    seed: int = 7
    index_code: str = "000300.SH"
    fundamental_lag_sessions: int = 60
    factor_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FACTOR_WEIGHTS))
    start: date | None = None
    end: date | None = None
    fees: FeeConfig = field(default_factory=FeeConfig)
    annualization: int = 252
    risk_free_rate: float = 0.0
    strategy_name: str = "illustrative_multifactor"

    def __post_init__(self) -> None:
        self.start = as_date(self.start) if self.start else None
        self.end = as_date(self.end) if self.end else None
        if not isinstance(self.fees, FeeConfig):
            self.fees = FeeConfig(**self.fees)
        self.validate()

    def validate(self) -> None:
        if self.initial_cash <= 0:
            raise ValueError("initial_cash 必须为正")
        if self.top_n < 1:
            raise ValueError("top_n 必须 >= 1")
        if not 0 < self.gross_exposure <= 1:
            raise ValueError("gross_exposure 必须在 (0, 1] 内")
        if not 0 < self.max_weight <= 1:
            raise ValueError("max_weight 必须在 (0, 1] 内")
        if self.max_one_way_turnover <= 0:
            raise ValueError("max_one_way_turnover 必须为正")
        if self.rebalance_every < 1:
            raise ValueError("rebalance_every 必须 >= 1")
        if not 0 < self.participation_rate <= 1:
            raise ValueError("participation_rate 必须在 (0, 1] 内")
        if self.fill_price not in FILL_PRICES:
            raise ValueError(f"fill_price 仅支持 {FILL_PRICES}")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps 不能为负")
        if self.fundamental_lag_sessions < 1:
            raise ValueError("fundamental_lag_sessions 必须 >= 1")
        self.fees.validate()

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.start is not None:
            payload["start"] = self.start.isoformat()
        if self.end is not None:
            payload["end"] = self.end.isoformat()
        return payload
