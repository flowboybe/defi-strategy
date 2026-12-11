"""Быстрая выгрузка событий пула через Envio HyperSync.

Отдаёт те же сырые логи, что и ``eth_getLogs``, но на порядки быстрее публичного RPC:
сервер сам сканирует диапазон и возвращает ``next_block``, с которого продолжать.
Вместе с логами приходят timestamps их блоков, поэтому отдельный проход
по заголовкам блоков не нужен.

Ключ (``ENVIO_API_TOKEN`` в .env) передаётся только в заголовке и не попадает в логи.
"""
from __future__ import annotations

import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from rhlp.indexer import COLUMNS, decode_log, segment_path
from rhlp.rpc import _session

log = logging.getLogger(__name__)

ANCHOR_BLOCKS = 1_000     # храним один timestamp на каждые ~1000 блоков (~2 мин)


class HyperSyncError(Exception):
    pass


class HyperSync:
    def __init__(self, url: str, token: str, timeout: float = 60.0, max_retries: int = 30):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._headers = {"Authorization": f"Bearer {token}"}

    def _query(self, body: dict) -> dict:
        delay, last, failures = 1.0, "", 0
        while failures < self.max_retries:
            try:
                # соединение переиспользуется: ответы мелкие (1–3 тыс. логов), и handshake съедал бы всё время
                r = _session().post(f"{self.url}/query", json=body, headers=self._headers, timeout=self.timeout)
            except requests.RequestException as e:
                last = type(e).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}"
                if r.status_code == 429:
                    # исчерпан лимит тарифа — это не сбой: ждём сброса окна и попытку не засчитываем.
                    # Случайная добавка разводит потоки, иначе одни и те же выбирают всю квоту окна первыми.
                    time.sleep(_reset_seconds(r) + random.uniform(0, 5))
                    continue
                if r.status_code in (401, 403):
                    raise HyperSyncError(f"{last}: проверьте ENVIO_API_TOKEN (бесплатный ключ живёт 14 дней)")
                if r.status_code < 500:
                    raise HyperSyncError(f"{last}: {r.text[:200]}")
            failures += 1
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
        raise HyperSyncError(f"HyperSync: {self.max_retries} неудачных попыток подряд ({last})")

    def fetch(self, address: str, start: int, end: int) -> tuple[list[tuple], dict[int, int]]:
        """Все события ``address`` в блоках [start, end] (кортежи в порядке COLUMNS) и timestamps их блоков."""
        rows: list[tuple] = []
        times: dict[int, int] = {}
        cur = start
        while cur <= end:
            res = self._query({
                "from_block": cur,
                "to_block": end + 1,          # верхняя граница не включается
                "logs": [{"address": [address]}],
                "field_selection": {
                    "block": ["number", "timestamp"],
                    "log": ["block_number", "log_index", "data", "topic0", "topic1", "topic2", "topic3"],
                },
            })
            for part in res["data"]:
                for b in part.get("blocks") or []:
                    times[_int(b["number"])] = _int(b["timestamp"])
                for lg in part.get("logs") or []:
                    row = decode_log(_as_rpc_log(lg))
                    if row is not None:
                        rows.append(tuple(row[c] for c in COLUMNS))     # кортеж втрое компактнее dict
            nxt = res["next_block"]
            if nxt <= cur:
                raise HyperSyncError(f"выгрузка не продвигается: next_block={nxt}, from_block={cur}")
            cur = nxt
        return rows, times


def _reset_seconds(r: requests.Response) -> float:
    """Через сколько секунд сервер обещает сбросить окно лимита."""
    try:
        return min(max(float(r.headers.get("x-ratelimit-reset", 10)), 1.0), 60.0)
    except ValueError:
        return 10.0


def _int(x: int | str) -> int:
    return int(x, 16) if isinstance(x, str) else int(x)


def _as_rpc_log(lg: dict) -> dict:
    """Лог HyperSync -> формат eth_getLogs, чтобы декодер был общим для обоих источников."""
    return {
        "blockNumber": hex(_int(lg["block_number"])),
        "logIndex": hex(_int(lg["log_index"])),
        "data": lg.get("data") or "0x",
        "topics": [lg[k] for k in ("topic0", "topic1", "topic2", "topic3") if lg.get(k)],
    }


def _times_path(times_dir: Path, start: int, end: int) -> Path:
    return times_dir / f"times_{start:010d}_{end:010d}.parquet"


def _save(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _thin(times: dict[int, int]) -> pd.DataFrame:
    """Первый блок каждой тысячи плюс последний: все события остаются внутри якорей."""
    df = pd.DataFrame(sorted(times.items()), columns=["block", "timestamp"]).astype("int64")
    keep = ~(df["block"] // ANCHOR_BLOCKS).duplicated()
    if len(df):
        keep.iloc[-1] = True
    return df[keep]


def fetch_segment(hs: HyperSync, address: str, start: int, end: int, logs_dir: Path, times_dir: Path) -> int:
    rows, times = hs.fetch(address, start, end)
    missing = {r[0] for r in rows} - times.keys()
    if missing:
        raise HyperSyncError(f"нет timestamps для {len(missing)} блоков в {start}-{end}")
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["event"] = df["event"].astype("string")
    for c in ("tick", "tick_lower", "tick_upper"):
        df[c] = df[c].astype("Int32")
    _save(_thin(times), _times_path(times_dir, start, end))
    _save(df, segment_path(logs_dir, start, end))       # логи последними: файл логов = сегмент готов
    return len(df)


def fetch_all(hs: HyperSync, address: str, start_block: int, end_block: int, raw_dir: Path,
              segment_blocks: int = 50_000, workers: int = 4) -> None:
    """Выгружает логи в raw_dir/logs и собирает raw_dir/block_times.parquet. Возобновляема."""
    logs_dir, times_dir = raw_dir / "logs", raw_dir / "times"
    logs_dir.mkdir(parents=True, exist_ok=True)
    times_dir.mkdir(parents=True, exist_ok=True)
    segs = [(s, min(s + segment_blocks - 1, end_block)) for s in range(start_block, end_block + 1, segment_blocks)]
    todo = [(a, b) for a, b in segs
            if not (segment_path(logs_dir, a, b).exists() and _times_path(times_dir, a, b).exists())]
    log.info("segments: %d total, %d to fetch", len(segs), len(todo))
    done = len(segs) - len(todo)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_segment, hs, address, a, b, logs_dir, times_dir): (a, b) for a, b in todo}
        try:
            for f in as_completed(futs):
                n = f.result()
                done += 1
                log.info("[%d/%d] blocks %d-%d: %d logs", done, len(segs), *futs[f], n)
        except Exception:
            ex.shutdown(cancel_futures=True)      # не продолжать очередь после ошибки
            raise
    anchors = pd.concat([pd.read_parquet(_times_path(times_dir, a, b)) for a, b in segs], ignore_index=True)
    _save(anchors.sort_values("block").reset_index(drop=True), raw_dir / "block_times.parquet")
    log.info("block anchors: %d", len(anchors))
