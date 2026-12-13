"""Индексер событий Uniswap V3 пула через eth_getLogs.

Выгружает ВСЕ события пула (Swap, Mint, Burn, Collect, Flash, CollectProtocol,
SetFeeProtocol, Initialize) сегментами по ``segment_blocks`` блоков; каждый
сегмент пишется в отдельный parquet — выгрузка возобновляема и параллельна.
Внутри сегмента размер запроса адаптивный: при отказе ноды диапазон
делится пополам, после успеха растёт обратно.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.loaders.rpc import as_signed, decode_words, event_topic

from rhlp.rpc import RangeTooLarge, Rpc

log = logging.getLogger(__name__)

TOPICS = {
    event_topic("Swap(address,address,int256,int256,uint160,uint128,int24)"): "swap",
    event_topic("Mint(address,address,int24,int24,uint128,uint256,uint256)"): "mint",
    event_topic("Burn(address,int24,int24,uint128,uint256,uint256)"): "burn",
    event_topic("Collect(address,address,int24,int24,uint128,uint128)"): "collect",
    event_topic("Flash(address,address,uint256,uint256,uint256,uint256)"): "flash",
    event_topic("CollectProtocol(address,address,uint128,uint128)"): "collect_protocol",
    event_topic("SetFeeProtocol(uint8,uint8,uint8,uint8)"): "set_fee_protocol",
    event_topic("Initialize(uint160,int24)"): "initialize",
}

COLUMNS = ["block", "log_index", "event", "amount0", "amount1", "sqrt_price_x96",
           "liquidity", "tick", "tick_lower", "tick_upper", "paid0", "paid1"]


def decode_log(lg: dict) -> dict | None:
    kind = TOPICS.get(lg["topics"][0])
    if kind is None:
        return None
    row = dict.fromkeys(COLUMNS, np.nan)
    row["block"] = int(lg["blockNumber"], 16)
    row["log_index"] = int(lg["logIndex"], 16)
    row["event"] = kind
    t = lg["topics"]
    if kind == "swap":
        w = decode_words(lg["data"], 5)
        row.update(amount0=as_signed(w[0]), amount1=as_signed(w[1]), sqrt_price_x96=w[2],
                   liquidity=w[3], tick=as_signed(w[4]))
    elif kind == "mint":
        w = decode_words(lg["data"], 4)        # sender, amount, amount0, amount1
        row.update(liquidity=w[1], amount0=w[2], amount1=w[3],
                   tick_lower=as_signed(int(t[2], 16)), tick_upper=as_signed(int(t[3], 16)))
    elif kind == "burn":
        w = decode_words(lg["data"], 3)        # amount, amount0, amount1
        row.update(liquidity=w[0], amount0=w[1], amount1=w[2],
                   tick_lower=as_signed(int(t[2], 16)), tick_upper=as_signed(int(t[3], 16)))
    elif kind == "collect":
        w = decode_words(lg["data"], 3)        # recipient, amount0, amount1
        row.update(amount0=w[1], amount1=w[2],
                   tick_lower=as_signed(int(t[2], 16)), tick_upper=as_signed(int(t[3], 16)))
    elif kind == "flash":
        w = decode_words(lg["data"], 4)        # amount0, amount1, paid0, paid1
        row.update(amount0=w[0], amount1=w[1], paid0=w[2], paid1=w[3])
    elif kind == "collect_protocol":
        w = decode_words(lg["data"], 2)
        row.update(amount0=w[0], amount1=w[1])
    elif kind == "set_fee_protocol":
        w = decode_words(lg["data"], 4)        # old0, old1, new0, new1
        row.update(paid0=w[2], paid1=w[3])     # храним новые feeProtocol0/1 в paid0/paid1
    elif kind == "initialize":
        w = decode_words(lg["data"], 2)
        row.update(sqrt_price_x96=w[0], tick=as_signed(w[1]))
    for k in ("amount0", "amount1", "sqrt_price_x96", "liquidity", "paid0", "paid1"):
        if row[k] is not None and not (isinstance(row[k], float) and np.isnan(row[k])):
            row[k] = float(row[k])
    return row


def fetch_range(rpc: Rpc, address: str, start: int, end: int, chunk: int = 6000,
                max_chunk: int = 2_000_000, min_chunk: int = 50) -> list[dict]:
    rows: list[dict] = []
    cur = start
    while cur <= end:
        to = min(cur + chunk - 1, end)
        try:
            logs = rpc.get_logs(address, cur, to)
        except RangeTooLarge:
            if chunk <= min_chunk:
                raise
            chunk = max(min_chunk, chunk // 2)
            continue
        for lg in logs:
            r = decode_log(lg)
            if r is not None:
                rows.append(r)
        cur = to + 1
        # растим окно, если логов мало относительно лимита 10k
        if len(logs) < 2500:
            chunk = min(chunk * 2, max_chunk)
        elif len(logs) > 8000:
            chunk = max(min_chunk, int(chunk * 0.7))
    return rows


def segment_path(out_dir: Path, start: int, end: int) -> Path:
    return out_dir / f"logs_{start:010d}_{end:010d}.parquet"


def fetch_segment(rpc: Rpc, address: str, start: int, end: int, out_dir: Path) -> tuple[int, int, int]:
    path = segment_path(out_dir, start, end)
    if path.exists():
        return start, end, -1
    rows = fetch_range(rpc, address, start, end)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["event"] = df["event"].astype("string")
    for c in ("tick", "tick_lower", "tick_upper"):
        df[c] = df[c].astype("Int32")
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return start, end, len(df)


def fetch_all(rpc: Rpc, address: str, start_block: int, end_block: int, out_dir: Path,
              segment_blocks: int = 500_000, workers: int = 6) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    segs = []
    s = start_block
    while s <= end_block:
        e = min(s + segment_blocks - 1, end_block)
        segs.append((s, e))
        s = e + 1
    todo = [(a, b) for a, b in segs if not segment_path(out_dir, a, b).exists()]
    log.info("segments: %d total, %d to fetch", len(segs), len(todo))
    done = len(segs) - len(todo)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_segment, rpc, address, a, b, out_dir): (a, b) for a, b in todo}
        for f in as_completed(futs):
            a, b, n = f.result()
            done += 1
            log.info("[%d/%d] blocks %d-%d: %d logs", done, len(segs), a, b, n)


def first_missing_block(out_dir: Path, start_block: int, end_block: int) -> int | None:
    """Первый блок диапазона, не покрытый файлами сегментов (любого размера); None — покрыто всё."""
    cur = start_block
    for f in sorted(out_dir.glob("logs_*.parquet")):
        a, b = (int(x) for x in f.stem.split("_")[1:])
        if a > cur:
            break
        cur = max(cur, b + 1)
    return cur if cur <= end_block else None


def load_logs(out_dir: Path) -> pd.DataFrame:
    files = sorted(out_dir.glob("logs_*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["block", "log_index"]).reset_index(drop=True)


# ------------------------------------------------------------------ timestamps
def fetch_block_times(rpc: Rpc, start_block: int, end_block: int, step: int, out_path: Path,
                      batch: int = 5, workers: int = 2) -> pd.DataFrame:
    """Якорные timestamps каждые ``step`` блоков (batch JSON-RPC).

    Время блока на Robinhood Chain непостоянно (~0.1–0.2 c), поэтому
    линейная интерполяция по двум концам диапазона даёт ошибку в часы;
    кусочно-линейная по якорям через ``step`` блоков — секунды.
    """
    if out_path.exists():
        return pd.read_parquet(out_path)
    blocks = list(range(start_block, end_block + 1, step))
    if blocks[-1] != end_block:
        blocks.append(end_block)
    chunks = [blocks[i:i + batch] for i in range(0, len(blocks), batch)]
    res: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (bl, ts) in enumerate(zip(chunks, ex.map(rpc.block_timestamps, chunks))):
            res.update(zip(bl, ts))
            if i % 100 == 0:
                log.info("block anchors: %d/%d batches", i + 1, len(chunks))
    df = pd.DataFrame({"block": list(res), "timestamp": list(res.values())}).sort_values("block")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def blocks_to_time(blocks: np.ndarray, anchors: pd.DataFrame) -> np.ndarray:
    return np.interp(blocks, anchors["block"].to_numpy(), anchors["timestamp"].to_numpy())
