from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from fractal.strategies.tau_reset_strategy import TauResetParams

from rhlp import config as C
from rhlp.backtest import run, window
from rhlp.entity import price_impact
from rhlp.strategies import (
    AdaptiveTauParams,
    AdaptiveTauReset,
    FixedRangeLiquidityProvisionParams,
    Hodl,
    HodlParams,
    PassiveRange,
    TauResetBaseline,
    full_range_bounds,
    passive_bounds,
)

OBJECTIVE = "sharpe"   # fractal StrategyMetrics.sharpe

GRIDS: dict[str, list[dict]] = {
    "tau_baseline": [{"TAU": t} for t in (5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000)],
    "adaptive": [
        {"K": k, "H": h, "HALFLIFE": hl, "DELAY": d}
        for k, h, hl, d in itertools.product((1.0, 1.5, 2.0, 3.0, 4.0), (6, 24, 72), (12, 48), (0, 1, 3, 6, 12))
    ],
    "v3_passive": [{"WIDTH": w} for w in (0.025, 0.05, 0.10, 0.20, 0.30, 0.50)],
    "v2_full_range": [{}],
    "hodl": [{}],
}


def make_strategy(kind: str, params: dict, df: pd.DataFrame, warmup_prices: np.ndarray | None = None,
                  model_costs: bool = True):
    if kind == "tau_baseline":
        return TauResetBaseline(TauResetParams(TAU=params["TAU"], INITIAL_BALANCE=C.INITIAL_BALANCE),
                                model_costs=model_costs)
    if kind == "adaptive":
        return AdaptiveTauReset(AdaptiveTauParams(**params), warmup_prices=warmup_prices, model_costs=model_costs)

    if kind == "v3_passive":
        lo, hi = passive_bounds(float(df["price"].iloc[0]), params["WIDTH"])
        return PassiveRange(FixedRangeLiquidityProvisionParams(lo, hi, INITIAL_BALANCE=C.INITIAL_BALANCE),
                            model_costs=model_costs)

    if kind == "v2_full_range":
        lo, hi = full_range_bounds()
        return PassiveRange(FixedRangeLiquidityProvisionParams(lo, hi, INITIAL_BALANCE=C.INITIAL_BALANCE),
                            model_costs=model_costs)

    if kind == "hodl":
        impact = price_impact(C.INITIAL_BALANCE * HodlParams.ETH_SHARE,
                              float(df["price"].iloc[0]), float(df["liquidity"].iloc[0]))
        return Hodl(entry_impact=impact, model_costs=model_costs)

    raise ValueError(kind)


def split(hourly: pd.DataFrame, period: tuple) -> tuple[pd.DataFrame, np.ndarray]:
    df = window(hourly, *period)
    before = hourly[hourly.index <= pd.Timestamp(period[0])]
    return df, before["price"].to_numpy()[-C.WARMUP_HOURS:]


def evaluate(kind: str, params: dict, df: pd.DataFrame, warmup: np.ndarray | None,
             model_costs: bool = True, return_strategy: bool = False):
    strat = make_strategy(kind, params, df, warmup, model_costs=model_costs)
    nav, m = run(strat, df)
    m.update({f"param_{k}": v for k, v in params.items()})
    m["strategy"] = kind

    if kind == "adaptive" and strat.tau_history:
        m["tau_mean"] = float(np.mean(strat.tau_history))
    if return_strategy:
        return nav, m, strat
    return nav, m


def position_ranges(strat) -> pd.DataFrame:
    from rhlp.strategies import LP
    res = strat.last_result
    rows = [(t, s[LP].price_lower or np.nan, s[LP].price_upper or np.nan)
            for t, s in zip(res.timestamps, res.internal_states)]
    return pd.DataFrame(rows, columns=["time", "lower", "upper"]).set_index("time")
