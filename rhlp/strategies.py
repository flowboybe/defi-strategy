from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from fractal.core.base import Action, ActionToTake, BaseStrategy, BaseStrategyParams, NamedEntity
from fractal.core.entities.simple.spot import SimpleSpotExchange
from fractal.strategies.fixed_range_liquidity_provision import (
    FixedRangeLiquidityProvision,
    FixedRangeLiquidityProvisionParams,)
from fractal.strategies.tau_reset_strategy import TauResetParams, TauResetStrategy
from rhlp import config as C
from rhlp.entity import RHUniswapV3LPEntity

LP = "UNISWAP_V3"
SPOT = "SPOT"
LOG_TICK = math.log(1.0001)


def _cash(strategy: BaseStrategy) -> float:
    return strategy.get_entity(LP).internal_state.cash


class TauResetBaseline(TauResetStrategy):
    def __init__(self, params: TauResetParams, *args, model_costs: bool = True, **kwargs):
        self._model_costs = model_costs
        kwargs.setdefault("token0_decimals", C.TOKEN0_DECIMALS)
        kwargs.setdefault("token1_decimals", C.TOKEN1_DECIMALS)
        kwargs.setdefault("tick_spacing", C.TICK_SPACING)
        super().__init__(params, *args, **kwargs)

    def set_up(self):
        self.register_entity(NamedEntity(LP, RHUniswapV3LPEntity(model_costs=self._model_costs)))


@dataclass
class AdaptiveTauParams(BaseStrategyParams):
    K: float = 2.0
    H: float = 24.0
    HALFLIFE: float = 24.0
    DELAY: int = 0
    MIN_TAU: int = 5
    MAX_TAU: int = 4000
    INITIAL_BALANCE: float = C.INITIAL_BALANCE


class AdaptiveTauReset(BaseStrategy[AdaptiveTauParams]):
    def __init__(self, params: AdaptiveTauParams | None = None,
                 *args,
                 warmup_prices: np.ndarray | None = None, model_costs: bool = True, **kwargs):
        self._model_costs = model_costs
        super().__init__(*args, params=params, **kwargs)
        self._lam = 0.5 ** (1.0 / self._params.HALFLIFE)
        self._var: float | None = None
        self._last_price: float | None = None
        self._out_bars = 0
        self.deposited = False
        self.tau_history: list[float] = []

        if warmup_prices is not None and len(warmup_prices) > 1:
            for p in np.asarray(warmup_prices, dtype=float):
                self._update_vol(p)

    def set_up(self):
        self.register_entity(NamedEntity(LP, RHUniswapV3LPEntity(model_costs=self._model_costs)))

    def _update_vol(self, price: float) -> None:
        if self._last_price is not None and price > 0:
            r = math.log(price / self._last_price)
            self._var = r * r if self._var is None else self._lam * self._var + (1 - self._lam) * r * r
        self._last_price = price

    @property
    def sigma(self) -> float:
        return math.sqrt(self._var) if self._var else 0.0

    def current_tau(self) -> float:
        p = self._params
        width = p.K * self.sigma * math.sqrt(p.H)
        return float(np.clip(width / LOG_TICK, p.MIN_TAU, p.MAX_TAU))

    def predict(self) -> list[ActionToTake]:
        lp: RHUniswapV3LPEntity = self.get_entity(LP)
        price = lp.global_state.price
        self._update_vol(price)

        if not self.deposited:
            self.deposited = True
            return [ActionToTake(LP, Action("deposit", {"amount_in_notional": self._params.INITIAL_BALANCE}))] \
                + self._open()

        if not lp.is_position:
            return self._open()

        if lp.internal_state.price_lower <= price <= lp.internal_state.price_upper:
            self._out_bars = 0
            return []

        self._out_bars += 1
        if self._out_bars <= self._params.DELAY:
            return []

        self._out_bars = 0

        return [ActionToTake(LP, Action("close_position", {}))] + self._open()

    def _open(self) -> list[ActionToTake]:
        price = self.get_entity(LP).global_state.price
        tau = self.current_tau()
        self.tau_history.append(tau)
        return [ActionToTake(LP, Action("open_position", {
            "amount_in_notional": _cash,
            "price_lower": price * 1.0001 ** (-tau),
            "price_upper": price * 1.0001 ** tau,}))]


@dataclass
class HodlParams(BaseStrategyParams):
    INITIAL_BALANCE: float = C.INITIAL_BALANCE
    ETH_SHARE: float = 0.5

# покупаем ETH_SHARE в WETH и держим
class Hodl(BaseStrategy[HodlParams]):
    def __init__(self, *args, entry_impact: float = 0.0, model_costs: bool = True, **kwargs):
        # вход — такой же своп через пул, как у LP: комиссия пула + price impact
        self._trading_fee = C.POOL_FEE_RATE + entry_impact if model_costs else 0.0
        self.entry_impact = entry_impact if model_costs else 0.0
        super().__init__(*args, **kwargs)

    def set_up(self):
        self.entered = False
        self.register_entity(NamedEntity(SPOT, SimpleSpotExchange(trading_fee=self._trading_fee)))

    def predict(self) -> list[ActionToTake]:
        if self.entered:
            return []
        self.entered = True
        p = self._params

        return [ActionToTake(SPOT, Action("deposit", {"amount_in_notional": p.INITIAL_BALANCE})),
                ActionToTake(SPOT, Action("buy", {"amount_in_notional": p.INITIAL_BALANCE * p.ETH_SHARE}))]


class PassiveRange(FixedRangeLiquidityProvision):
    def __init__(self, params: FixedRangeLiquidityProvisionParams, *args, model_costs: bool = True, **kwargs):
        self._model_costs = model_costs
        kwargs.setdefault("token0_decimals", C.TOKEN0_DECIMALS)
        kwargs.setdefault("token1_decimals", C.TOKEN1_DECIMALS)
        super().__init__(params, *args, **kwargs)

    def set_up(self):
        self.register_entity(NamedEntity(LP, RHUniswapV3LPEntity(model_costs=self._model_costs)))


MAX_TICK = 887272


def full_range_bounds() -> tuple[float, float]:
    scale = 10 ** (C.TOKEN0_DECIMALS - C.TOKEN1_DECIMALS)
    return 1.0001 ** (-MAX_TICK) * scale, 1.0001 ** MAX_TICK * scale


def passive_bounds(p0: float, half_width_pct: float) -> tuple[float, float]:
    return p0 * (1 - half_width_pct), p0 * (1 + half_width_pct)
