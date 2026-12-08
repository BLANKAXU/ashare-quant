"""按数据源限速，并对瞬时失败做有限次退避。

新浪、腾讯、东财各自一条队列。并行抓日线时共用同一把限速器，
避免线程池把某一家打满。风险警示板不走这里。
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any

# 起步偏保守：大约每源 8–12 次/秒。东财再低一档，日线只作为降级源。
DEFAULT_SOURCE_QPS: dict[str, float] = {"sina": 10.0, "tx": 10.0, "em": 8.0}
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE = 0.5
DEFAULT_BACKOFF_CAP = 8.0

_RETRYABLE_TYPES = {
    "timeouterror",
    "connecttimeout",
    "readtimeout",
    "connectionerror",
    "connectionreseterror",
    "connectionabortederror",
    "brokenpipeerror",
    "protocolerror",
    "chunkedencodingerror",
    "remotedisconnected",
    "sslerror",
    "proxyerror",
    "newconnectionerror",
    "maxretryerror",
}

_RETRYABLE_TEXT = (
    "429",
    "too many request",
    "rate limit",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "temporarily unavailable",
    "temporary failure",
    "remote disconnected",
    "remote end closed",
    "chunked",
    "max retries exceeded",
    "eof occurred",
    "broken pipe",
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return float(raw)


def default_source_qps() -> dict[str, float]:
    """环境变量可覆盖默认 QPS：ASHARE_SINA_QPS / ASHARE_TX_QPS / ASHARE_EM_QPS。"""
    return {
        "sina": _env_float("ASHARE_SINA_QPS", DEFAULT_SOURCE_QPS["sina"]),
        "tx": _env_float("ASHARE_TX_QPS", DEFAULT_SOURCE_QPS["tx"]),
        "em": _env_float("ASHARE_EM_QPS", DEFAULT_SOURCE_QPS["em"]),
    }


def default_max_attempts() -> int:
    raw = os.environ.get("ASHARE_HIST_ATTEMPTS")
    if raw is None or str(raw).strip() == "":
        return DEFAULT_MAX_ATTEMPTS
    return max(1, int(raw))


def is_empty_bars(frame: Any) -> bool:
    """None 或空表。有行但列坏了不算空棒，调用方应直接降级，不要当成瞬时故障重试。"""
    if frame is None:
        return True
    empty = getattr(frame, "empty", None)
    if empty is None:
        return False
    return bool(empty)


def is_retryable_error(exc: BaseException) -> bool:
    """429、超时、连接被重置一类。结构错误和单位识别失败不重试。"""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in {429, 500, 502, 503, 504}:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__.lower() in _RETRYABLE_TYPES:
        return True
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE_TEXT)


class SourceRateLimiter:
    """每个源独立的最小间隔。qps<=0 表示该源不限速。"""

    def __init__(
        self,
        qps: dict[str, float] | None = None,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ):
        self._clock = clock or time.monotonic
        self._sleep = sleep or time.sleep
        self._lock = threading.Lock()
        self._next: dict[str, float] = {}
        self._qps: dict[str, float] = {}
        self.set_qps(qps if qps is not None else default_source_qps())

    def set_qps(self, qps: dict[str, float]) -> None:
        cleaned = {str(key): float(value) for key, value in qps.items()}
        with self._lock:
            self._qps.update(cleaned)

    def qps(self, source: str) -> float:
        with self._lock:
            return float(self._qps.get(source, 0.0))

    def interval(self, source: str) -> float:
        pace = self.qps(source)
        if pace <= 0:
            return 0.0
        return 1.0 / pace

    def acquire(self, source: str) -> None:
        with self._lock:
            pace = float(self._qps.get(source, 0.0))
            if pace <= 0:
                return
            interval = 1.0 / pace
            now = self._clock()
            scheduled = self._next.get(source, 0.0)
            start = now if now > scheduled else scheduled
            self._next[source] = start + interval
            delay = start - now
        if delay > 0:
            self._sleep(delay)


def call_with_limit(
    source: str,
    fn: Callable[[], Any],
    limiter: SourceRateLimiter,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    sleep: Callable[[float], None] | None = None,
    backoff_base: float = DEFAULT_BACKOFF_BASE,
    backoff_cap: float = DEFAULT_BACKOFF_CAP,
) -> Any:
    """先占该源的速率额度，再调用。

    429、空表和瞬时网络错误按指数退避重试。同一源、同一次请求最多
    ``max_attempts`` 次（含第一次）。耗尽后把最后一次异常或空表交回去，
    由新浪 → 腾讯 → 东财的降级链决定要不要换源。
    """
    attempts = max(1, int(max_attempts))
    pause = sleep or time.sleep
    delay = float(backoff_base)
    last_empty: Any = None
    for attempt in range(1, attempts + 1):
        limiter.acquire(source)
        try:
            result = fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable_error(exc):
                raise
            pause(min(delay, backoff_cap))
            delay = min(delay * 2, backoff_cap)
            continue
        if is_empty_bars(result) and attempt < attempts:
            last_empty = result
            pause(min(delay, backoff_cap))
            delay = min(delay * 2, backoff_cap)
            continue
        return result
    return last_empty
