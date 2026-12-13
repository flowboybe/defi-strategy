from __future__ import annotations
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.core.base import BaseStrategy, Observation
from fractal.core.entities import UniswapV3LPGlobalState
from fractal.core.entities.simple.spot import SimpleSpotExchangeGlobalState
from rhlp import config as C
from rhlp.strategies import LP, SPOT

HOURLY_CSV = C.ROOT / "data" / "processed" / "pool_hourly.csv"
HOURS_PER_YEAR = 24 * 365


def load_hourly(path: Path = HOURLY_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="time", parse_dates=["time"])
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def window(df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    return df[(df.index > pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


def build_observations(df: pd.DataFrame) -> list[Observation]:
    obs = []
    for t, r in df.iterrows():
        obs.append(Observation(timestamp=t.to_pydatetime(), states={
            LP: UniswapV3LPGlobalState(
                tvl=float(r.tvl), volume=float(r.volume), fees=float(r.fees),
                liquidity=float(r.liquidity), price=float(r.price),
                fee_growth0=float(r.fee_growth0), fee_growth1=float(r.fee_growth1))}))
    return obs


def build_spot_observations(df: pd.DataFrame) -> list[Observation]:
    return [Observation(timestamp=t.to_pydatetime(), states={
        SPOT: SimpleSpotExchangeGlobalState(open=float(r.open), high=float(r.high), low=float(r.low),
                                            close=float(r.price), volume=float(r.volume))})
        for t, r in df.iterrows()]


def run(strategy: BaseStrategy, df: pd.DataFrame) -> tuple[pd.Series, dict]:
    is_spot = SPOT in strategy.get_all_available_entities()
    obs = build_spot_observations(df) if is_spot else build_observations(df)
    result = strategy.run(obs)
    strategy.last_result = result
    nav =pd.Series([sum(b.values()) for b in result.balances], index=df.index, name="nav")
    m = asdict(result.get_default_metrics())
    m.update(extra_metrics(strategy, nav, df))

    return nav, m


def extra_metrics(strategy: BaseStrategy, nav: pd.Series, df: pd.DataFrame) -> dict:
    out: dict = {}
    init = C.INITIAL_BALANCE
    out["net_pnl"] = float(nav.iloc[-1] - init)
    rets = nav.pct_change().dropna()
    years = len(nav) / HOURS_PER_YEAR
    out["ann_return_cagr"] = float((nav.iloc[-1] / init) ** (1 / years) - 1) if years > 0 else 0.0
    out["ann_vol"] = float(rets.std() * np.sqrt(HOURS_PER_YEAR))
    out["sharpe_hourly"] = float(rets.mean() / rets.std() * np.sqrt(HOURS_PER_YEAR)) if rets.std() > 0 else 0.0
    out["max_dd"] = float((nav / nav.cummax() - 1).min())
    ents = strategy.get_all_available_entities()

    if LP in ents:
        lp = ents[LP]
        out["fees_earned"] = float(lp.fees_earned_usd)
        out["swap_fees_paid"] = float(lp.swap_fee_spent)
        out["slippage_paid"] = float(lp.slippage_spent)
        out["gas_paid"] = float(lp.gas_spent)
        out["n_rebalances"] = int(max(lp.n_close, 0))
        out["turnover"] = float(strategy.execution_ledger.total_traded_notional / nav.mean())

    else:
        traded = float(strategy.execution_ledger.total_traded_notional)
        slip = traded * strategy.entry_impact
        out.update(fees_earned=0.0, swap_fees_paid=float(strategy.execution_ledger.total_fees_paid) - slip,
                   slippage_paid=slip, gas_paid=0.0, n_rebalances=0,
                   turnover=float(strategy.execution_ledger.total_traded_notional / nav.mean()))
    out["total_costs"] = out["swap_fees_paid"] + out["slippage_paid"] + out["gas_paid"]
    return out
