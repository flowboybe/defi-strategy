"""Минимальный потокобезопасный JSON-RPC клиент: ретраи, batch, адаптивный троттлинг.

Публичный RPC Robinhood Chain:
  * eth_getLogs — не более 10 000 логов и 10 000 000 блоков на запрос;
  * жёсткий rate limit (HTTP 429 после ~15 быстрых запросов), batch <= 5;
  * не archive по состоянию (eth_call только на ~последние минуты),
    но логи доступны за всю историю;
  * поле blockTimestamp в логах = 0x0, поэтому время берём из заголовков блоков.

URL с API-ключом никогда не попадает в тексты исключений и логи.
"""
from __future__ import annotations

import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

import requests

_local = threading.local()


class RpcError(Exception):
    pass


class RangeTooLarge(RpcError):
    """Нода отказалась отдавать логи: слишком широкий диапазон / слишком много логов."""


_RANGE_MARKERS = ("exceeds limit", "narrow the block range", "too many", "query returned more than",
                  "block range")


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        _local.session = s
    return s


class _Throttle:
    """Общий для всех потоков интервал между запросами; растёт на 429, медленно убывает."""

    def __init__(self, min_interval: float = 0.0, max_interval: float = 8.0):
        self.floor = min_interval
        self.interval = min_interval
        self.max_interval = max_interval
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.interval
        if t > now:
            time.sleep(t - now)

    def penalize(self) -> None:
        with self._lock:
            self.interval = min(max(self.interval * 2, 0.5), self.max_interval)

    def reward(self) -> None:
        with self._lock:
            self.interval = max(self.floor, self.interval * 0.9)


class Rpc:
    def __init__(self, url: str, timeout: float = 60.0, max_retries: int = 10, min_interval: float = 0.0):
        self.url = url
        self.host = urlparse(url).netloc
        self.timeout = timeout
        self.max_retries = max_retries
        self.throttle = _Throttle(min_interval)

    def _post(self, payload: Any) -> Any:
        delay = 1.0
        last = ""
        for attempt in range(self.max_retries):
            self.throttle.wait()
            try:
                r = _session().post(self.url, json=payload, timeout=self.timeout)
            except requests.RequestException as e:
                last = type(e).__name__
            else:
                if r.status_code == 429:
                    self.throttle.penalize()
                    last = "HTTP 429"
                    continue
                if r.status_code >= 500:
                    last = f"HTTP {r.status_code}"
                else:
                    try:
                        body = r.json()
                    except ValueError:
                        raise RpcError(f"{self.host}: HTTP {r.status_code}, non-JSON body") from None
                    self.throttle.reward()
                    return body            # 4xx с JSON-ошибкой разбирает call()
            time.sleep(delay + random.random())
            delay = min(delay * 2, 30)
        raise RpcError(f"{self.host}: giving up after {self.max_retries} attempts ({last})")

    def call(self, method: str, params: list) -> Any:
        resp = self._post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        if "error" in resp:
            msg = str(resp["error"].get("message", resp["error"]))
            if any(m in msg.lower() for m in _RANGE_MARKERS):
                raise RangeTooLarge(msg)
            raise RpcError(msg)
        return resp["result"]

    def batch(self, calls: list[tuple[str, list]]) -> list[Any]:
        payload = [{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]
        for attempt in range(self.max_retries):
            resp = self._post(payload)
            if isinstance(resp, dict):
                raise RpcError(str(resp.get("error", resp)))
            by_id = {x["id"]: x for x in resp}
            errors = [by_id[i]["error"] for i in range(len(calls)) if "error" in by_id[i]]
            # Alchemy отдаёт превышение CU/s как ошибку 429 внутри элементов batch
            if errors and all(e.get("code") == 429 for e in errors):
                self.throttle.penalize()
                time.sleep(1 + random.random())
                continue
            if errors:
                raise RpcError(str(errors[0]))
            return [by_id[i]["result"] for i in range(len(calls))]
        raise RpcError(f"{self.host}: batch throttled after {self.max_retries} attempts")

    # --- helpers
    def block_number(self) -> int:
        return int(self.call("eth_blockNumber", []), 16)

    def block_timestamp(self, block: int) -> int:
        return int(self.call("eth_getBlockByNumber", [hex(block), False])["timestamp"], 16)

    def block_timestamps(self, blocks: list[int]) -> list[int]:
        res = self.batch([("eth_getBlockByNumber", [hex(b), False]) for b in blocks])
        return [int(r["timestamp"], 16) for r in res]

    def first_block_at_or_after(self, ts: int, lo: int, hi: int) -> int:
        """Бинарный поиск первого блока с timestamp >= ts."""
        while lo < hi:
            mid = (lo + hi) // 2
            if self.block_timestamp(mid) < ts:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def get_logs(self, address: str, from_block: int, to_block: int) -> list[dict]:
        return self.call("eth_getLogs", [{"address": address, "fromBlock": hex(from_block), "toBlock": hex(to_block)}])

    def eth_call(self, to: str, data: str, block: str = "latest") -> str:
        return self.call("eth_call", [{"to": to, "data": data}, block])
