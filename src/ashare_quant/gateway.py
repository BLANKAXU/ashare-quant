"""券商网关占位。本 MVP 不实现仿真或实盘报单。"""

from __future__ import annotations

from typing import Protocol


class BrokerGateway(Protocol):
    def submit_order(self, order: dict) -> str: ...


class ResearchOnlyGateway:
    """未来如果要接 vn.py 或券商，应实现 BrokerGateway，并单独做合规审查。

    这里故意不能下单。研究回测不会调用它。
    """

    def submit_order(self, order: dict) -> str:
        raise NotImplementedError(
            "研究回测不连接券商，也不能做仿真报单。请勿把回测成交当成可下单接口。"
        )
