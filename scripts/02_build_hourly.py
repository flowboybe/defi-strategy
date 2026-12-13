"""Шаг 2. Сырые события -> часовые бары (data/processed/pool_hourly.csv) + on-chain сверка.

Сверка: берём свежий блок H, СРАЗУ читаем состояние пула на нём (публичный RPC хранит
состояние лишь несколько минут), затем досчитываем события от конца выборки до H и
сравниваем накопленные feeGrowthGlobal{0,1}X128/2^128 и балансы пула.
"""
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhlp import config as C  # noqa: E402
from rhlp.hourly import HourlyAggregator  # noqa: E402
from rhlp.indexer import fetch_all, first_missing_block  # noqa: E402
from rhlp.rpc import Rpc  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def _u256(hexstr: str) -> int:
    return int(hexstr, 16)


def onchain_snapshot(rpc: Rpc, block: int) -> dict:
    tag = hex(block)
    pad = C.POOL[2:].rjust(64, "0")
    return {
        "fee_growth0": _u256(rpc.eth_call(C.POOL, "0xf3058399", tag)) / 2**128,
        "fee_growth1": _u256(rpc.eth_call(C.POOL, "0x46141319", tag)) / 2**128,
        "balance0": _u256(rpc.eth_call(C.TOKEN0, "0x70a08231" + pad, tag)) / 10**C.TOKEN0_DECIMALS,
        "balance1": _u256(rpc.eth_call(C.TOKEN1, "0x70a08231" + pad, tag)) / 10**C.TOKEN1_DECIMALS,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = json.loads((RAW / "meta.json").read_text())
    anchors = pd.read_parquet(RAW / "block_times.parquet")
    end_ts = int(pd.Timestamp(meta["end_time"]).timestamp())

    missing = first_missing_block(RAW / "logs", meta["start_block"], meta["end_block"])
    if missing is not None:        # иначе недостающие часы молча заполнились бы последней ценой
        raise SystemExit(f"логи выгружены не полностью (нет блока {missing}); сначала завершите scripts/01_fetch_logs.py")

    agg = HourlyAggregator(anchors)
    files = sorted((RAW / "logs").glob("logs_*.parquet"))
    n_rows = 0
    for i, f in enumerate(files):
        df = pd.read_parquet(f)
        n_rows += len(df)
        agg.add(df)
        if i % 25 == 0:
            logging.info("aggregated %d/%d files", i + 1, len(files))
    hourly = agg.result(end_ts)
    OUT.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(OUT / "pool_hourly.csv")
    logging.info("hourly bars: %d (%s .. %s), events: %d", len(hourly), hourly.index[0], hourly.index[-1], n_rows)

    # ---------------- on-chain сверка
    # у бесплатного Alchemy getLogs — лишь 10 блоков, поэтому публичный RPC с запасом на 429
    rpc = Rpc(C.LOGS_RPC_URL, min_interval=0.5, max_retries=60)
    snap_path = RAW / "snapshot.json"             # снимок сохраняем: хвост можно докачивать повторным запуском
    if snap_path.exists():
        saved = json.loads(snap_path.read_text())
        head, snap = saved["block"], saved["state"]
    else:
        head = rpc.block_number() - 20
        snap = onchain_snapshot(rpc, head)
        snap_path.write_text(json.dumps({"block": head, "state": snap}, indent=2))
    ends = [meta["end_block"] + 1, head]
    # для сумм точное время не важно — хватает двух якорей
    tail_anchors = pd.DataFrame({"block": ends, "timestamp": rpc.block_timestamps(ends)})
    logging.info("snapshot at block %d, fetching tail: %d blocks", head, head - ends[0] + 1)
    fetch_all(rpc, C.POOL, ends[0], head, RAW / "tail", segment_blocks=100_000, workers=1)
    tail = pd.concat([pd.read_parquet(f) for f in sorted((RAW / "tail").glob("logs_*.parquet"))], ignore_index=True)
    t_agg = HourlyAggregator(tail_anchors)
    t_agg.fp0, t_agg.fp1, t_agg.last_price, t_agg.last_l = agg.fp0, agg.fp1, agg.last_price, agg.last_l
    if not tail.empty:
        t_agg.add(tail)
        t_h = pd.concat(t_agg.parts)
        tail_g0, tail_g1 = t_h["fee_growth0"].sum(), t_h["fee_growth1"].sum()
        tail_d0, tail_d1 = t_h["d0"].sum() / 10**C.TOKEN0_DECIMALS, t_h["d1"].sum() / 10**C.TOKEN1_DECIMALS
    else:
        tail_g0 = tail_g1 = tail_d0 = tail_d1 = 0.0
    est = {
        "fee_growth0": hourly["fee_growth0"].sum() + tail_g0,
        "fee_growth1": hourly["fee_growth1"].sum() + tail_g1,
        "balance0": hourly["balance0"].iloc[-1] + tail_d0,
        "balance1": hourly["balance1"].iloc[-1] + tail_d1,
    }
    report = {"block": head, "tail_events": len(tail)}
    for k in snap:
        report[k] = {"onchain": snap[k], "reconstructed": est[k],
                     "rel_err": (est[k] - snap[k]) / snap[k] if snap[k] else None}
    (OUT / "validation.json").write_text(json.dumps(report, indent=2))
    logging.info("validation: %s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
