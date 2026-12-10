import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fractal.strategies.tau_reset_strategy import TauResetParams  # noqa: E402

from rhlp import config as C  # noqa: E402
from rhlp.backtest import run  # noqa: E402
from rhlp.entity import price_impact  # noqa: E402
from rhlp.hourly import HourlyAggregator, sqrtp_to_price  # noqa: E402
from rhlp.strategies import (  # noqa: E402
    AdaptiveTauParams,
    AdaptiveTauReset,
    FixedRangeLiquidityProvisionParams,
    Hodl,
    PassiveRange,
    TauResetBaseline,
    full_range_bounds,
    passive_bounds,
)

L_POOL = 4.5e17

#быстрые тесты от LLM'ки

@pytest.fixture(scope="module")
def synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 24 * 20
    p = 3000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    vol = np.full(n, 6e6)
    fees = vol * C.POOL_FEE_RATE
    idx = pd.date_range("2026-07-03", periods=n, freq="h", tz="UTC")

    return pd.DataFrame(dict(
        price=p, open=p, high=p, low=p, liquidity=L_POOL, volume=vol, fees=fees, tvl=9.4e6,
        fee_growth0=fees * 0.5 / p * 1e18 * 0.75 / L_POOL,
        fee_growth1=fees * 0.5 * 1e6 * 0.75 / L_POOL), index=idx)


def test_price_impact_matches_virtual_reserve():
    # y_virt = L/1e12 * sqrt(P) ≈ 24.6M USDG при P=3000
    s = price_impact(246_475, 3000, L_POOL)
    assert s == pytest.approx(0.01, rel=1e-3)
    assert price_impact(0, 3000, L_POOL) == 0.0


def test_sqrtp_to_price():
    # sqrtPriceX96 инициализации пула (блок 1 506 281) -> ~1698 USDG/WETH
    assert sqrtp_to_price(np.array([3.265105e24]))[0] == pytest.approx(1698.4, rel=1e-3)


def test_aggregator_fee_growth_and_balances():
    anchors = pd.DataFrame({"block": [0, 3600], "timestamp": [0, 3600]})
    agg = HourlyAggregator(anchors)
    sqrtp = 3.265105e24
    df = pd.DataFrame({
        "block": [10, 20, 30], "log_index": [0, 0, 0],
        "event": ["mint", "set_fee_protocol", "swap"],
        "amount0": [1e18, np.nan, -1e15], "amount1": [2e9, np.nan, 2e6],
        "sqrt_price_x96": [np.nan, np.nan, sqrtp], "liquidity": [1e13, np.nan, 1e13],
        "tick": [None, None, -201946], "tick_lower": [None] * 3, "tick_upper": [None] * 3,
        "paid0": [np.nan, 4.0, np.nan], "paid1": [np.nan, 4.0, np.nan]})

    agg.add(df)
    h = agg.result(3600)
    row = h.iloc[-1]
    # комиссия 0.01 % с 2e6 raw USDG, протокол забирает 1/4
    assert row.fee_growth1 == pytest.approx(2e6 * 1e-4 * 0.75 / 1e13)
    assert row.balance0 == pytest.approx(1 - 1e-3)
    assert row.balance1 == pytest.approx(2000 + 2)
    assert row.n_swaps == 1


def test_all_strategies_run(synthetic):
    lo, hi = full_range_bounds()
    strategies = [
        TauResetBaseline(TauResetParams(TAU=50, INITIAL_BALANCE=C.INITIAL_BALANCE)),
        AdaptiveTauReset(AdaptiveTauParams(K=2, H=24, DELAY=2)),
        Hodl(),
        PassiveRange(FixedRangeLiquidityProvisionParams(lo, hi, INITIAL_BALANCE=C.INITIAL_BALANCE)),
        PassiveRange(FixedRangeLiquidityProvisionParams(*passive_bounds(3000, 0.1),
                                                        INITIAL_BALANCE=C.INITIAL_BALANCE))]

    for s in strategies:
        nav, m = run(s, synthetic)
        assert len(nav) == len(synthetic)
        assert np.isfinite(m["net_pnl"])
        assert nav.iloc[0] == pytest.approx(C.INITIAL_BALANCE, rel=0.05)


def test_adaptive_without_costs_is_not_worse_than_with(synthetic):
    _, with_costs = run(AdaptiveTauReset(AdaptiveTauParams(K=2, DELAY=0)), synthetic)
    _, no_costs = run(AdaptiveTauReset(AdaptiveTauParams(K=2, DELAY=0), model_costs=False), synthetic)
    assert no_costs["net_pnl"] >= with_costs["net_pnl"]
