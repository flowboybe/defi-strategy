import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhlp.hourly import HourlyAggregator  # noqa: E402
from rhlp.indexer import COLUMNS  # noqa: E402

ANCHORS = pd.DataFrame({"block": [0, 3600], "timestamp": [0, 3600]})


def _swap(block: int, amount0: float, liquidity: float) -> dict:
    row = dict.fromkeys(COLUMNS, np.nan)
    row.update(block=block, log_index=0, event="swap", amount0=amount0, amount1=-1.0,
               sqrt_price_x96=3.9e24, liquidity=liquidity)
    return row


@pytest.mark.parametrize("split_files", [False, True])
def test_swap_that_drains_pool_gives_no_phantom_fees(split_files):
    rows = [_swap(10, 1e15, 1e18), _swap(20, 1e21, 4e14)]       # вторая сделка вычерпывает ликвидность
    agg = HourlyAggregator(ANCHORS)
    for part in ([rows[:1], rows[1:]] if split_files else [rows]):
        agg.add(pd.DataFrame(part, columns=COLUMNS))
    h = agg.result(3600)
    assert h["fee_growth0"].sum() == pytest.approx((1e15 + 1e21) * agg.fee / 1e18)
