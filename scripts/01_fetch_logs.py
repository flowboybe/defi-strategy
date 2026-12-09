"""Шаг 1. Выгрузка всех событий пула и якорных timestamps блоков.

    python scripts/01_fetch_logs.py [--workers 2]

Заголовки блоков берутся через RPC_URL (ключевой провайдер, быстрый batch),
логи — через LOGS_RPC_URL (по умолчанию публичный RPC с широким диапазоном getLogs).

Результат: data/raw/logs/*.parquet, data/raw/block_times.parquet, data/raw/meta.json.
Выгрузка возобновляема: готовые сегменты пропускаются.
"""
import argparse
import json
import logging
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhlp import config as C  # noqa: E402
from rhlp.indexer import fetch_all, fetch_block_times  # noqa: E402
from rhlp.rpc import Rpc  # noqa: E402

RAW = ROOT / "data" / "raw"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--segment", type=int, default=500_000)
    ap.add_argument("--anchor-step", type=int, default=20_000, help="шаг якорных timestamps, блоков (~1 ч)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rpc = Rpc(C.RPC_URL, min_interval=0.5)
    logs_rpc = Rpc(C.LOGS_RPC_URL, min_interval=0.5)
    logging.info("headers via %s, logs via %s", rpc.host, logs_rpc.host)
    meta_path = RAW / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        head = rpc.block_number()
        end_block = rpc.first_block_at_or_after(int(C.DATA_END.timestamp()), C.POOL_CREATED_BLOCK, head) - 1
        meta = {"start_block": C.POOL_CREATED_BLOCK, "end_block": end_block,
                "end_time": C.DATA_END.isoformat(), "pool": C.POOL,
                "rpc_host": urlparse(C.RPC_URL).netloc}  # без пути: в нём может быть API-ключ
        RAW.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2))
    logging.info("range: %s", meta)

    fetch_block_times(rpc, meta["start_block"], meta["end_block"], step=args.anchor_step,
                      out_path=RAW / "block_times.parquet", batch=C.RPC_BATCH, workers=2)
    logging.info("block anchors done")
    fetch_all(logs_rpc, C.POOL, meta["start_block"], meta["end_block"], RAW / "logs",
              segment_blocks=args.segment, workers=args.workers)
    logging.info("all segments done")


if __name__ == "__main__":
    main()
