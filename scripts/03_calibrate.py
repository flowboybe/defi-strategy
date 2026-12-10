import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhlp import config as C
from rhlp.backtest import load_hourly
from rhlp.experiments import GRIDS, OBJECTIVE, evaluate, split

OUT = ROOT / "results"
_DATA = {}


def _init() -> None:
    _DATA["is"] = split(load_hourly(), C.IN_SAMPLE)


def _job(task: tuple[str, dict]) -> dict:
    kind, params = task
    df, warmup = _DATA["is"]
    _, m = evaluate(kind, params, df, warmup)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    tasks = [(k, p) for k, grid in GRIDS.items() for p in grid]
    print(f"in-sample {C.IN_SAMPLE[0]:%Y-%m-%d} .. {C.IN_SAMPLE[1]:%Y-%m-%d}, runs: {len(tasks)}")
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        rows = list(ex.map(_job, tasks, chunksize=4))
    res = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "calibration.csv", index=False)

    best = {}
    for kind, g in res.groupby("strategy"):
        row = g.sort_values(OBJECTIVE, ascending=False).iloc[0]
        best[kind] = {k[len("param_"):]: (row[k].item() if hasattr(row[k], "item") else row[k])
                      for k in g.columns if k.startswith("param_") and pd.notna(row[k])}
        print(f"{kind:14s} best {best[kind]}  sharpe={row['sharpe']:.2f}  apy={row['apy']:.2%}  "
              f"rebal={row['n_rebalances']}")
    (OUT / "best_params.json").write_text(json.dumps({"objective": OBJECTIVE, "params": best}, indent=2))


if __name__ == "__main__":
    main()
