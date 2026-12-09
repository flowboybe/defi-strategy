"""Шаг 2. Сырые события -> часовые бары (data/processed/pool_hourly.csv) + on-chain сверка.

Сверка: досчитываем события от конца выборки до свежего блока H и сравниваем
накопленные feeGrowthGlobal{0,1}X128/2^128 и балансы пула с eth_call на блоке H.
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
from rhlp.indexer import COLUMNS, decode_log, fetch_block_times, fetch_range  # noqa: E402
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
    rpc = Rpc(C.RPC_URL)
    head = rpc.block_number() - 20
    tail_rows = fetch_range(rpc, C.POOL, meta["end_block"] + 1, head)
    tail = pd.DataFrame(tail_rows, columns=COLUMNS)
    snap = onchain_snapshot(rpc, head)
    tail_anchors = fetch_block_times(rpc, meta["end_block"] + 1, head, step=10_000,
                                     out_path=RAW / "_tail_block_times.parquet")
    (RAW / "_tail_block_times.parquet").unlink(missing_ok=True)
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
