"""Uniswap V3 LP entity с реалистичными издержками для Robinhood Chain.

Расширяет ``fractal`` ``UniswapV3LPEntity`` двумя вещами:

1. **Price impact из ликвидности пула.** Перед каждым zap-свопом
   ``slippage_pct`` выставляется равным ``N / y_virt``, где ``N`` — объём
   свопа в USDG, а ``y_virt = L·√P`` — виртуальный резерв USDG активной
   ликвидности (формула V3 внутри тика: при покупке на ``Δy`` цена
   исполнения ``√P0·√P1 ≈ P0·(1 + Δy/(L√P0))``). Пересечение тиков с
   иной ликвидностью не моделируется.
2. **Gas по текущей цене ETH.** Газ задаётся в единицах gas и
   переводится в USDG по цене бара: ``units · gwei · 1e-9 · P``.
"""
from __future__ import annotations

import math

from fractal.core.entities import UniswapV3LPConfig, UniswapV3LPEntity

from rhlp import config as C

_LIQ_SCALE = 10 ** ((C.TOKEN0_DECIMALS + C.TOKEN1_DECIMALS) / 2)


def price_impact(notional: float, price: float, pool_liquidity_raw: float) -> float:
    """Доля потерь на price impact при свопе ``notional`` USDG через пул."""
    if notional <= 0 or price <= 0 or not pool_liquidity_raw or pool_liquidity_raw <= 0:
        return 0.0
    y_virt = pool_liquidity_raw / _LIQ_SCALE * math.sqrt(price)
    return min(notional / y_virt, C.MAX_SLIPPAGE)


def gas_usd(units: float, price: float) -> float:
    return units * C.GAS_PRICE_GWEI * 1e-9 * price


def make_config(model_costs: bool = True) -> UniswapV3LPConfig:
    return UniswapV3LPConfig(
        pool_fee_rate=C.POOL_FEE_RATE if model_costs else 0.0,
        slippage_pct=0.0,
        fee_model="fee_growth",          # точные дельты feeGrowth, уже за вычетом protocol fee
        token0_decimals=C.TOKEN0_DECIMALS,
        token1_decimals=C.TOKEN1_DECIMALS,
        notional_side="token1",          # token0 = WETH, token1 = USDG (стейбл)
    )


class RHUniswapV3LPEntity(UniswapV3LPEntity):
    """UniswapV3LPEntity + динамические slippage и gas. Ведёт счётчики издержек."""

    def __init__(self, config: UniswapV3LPConfig | None = None, model_costs: bool = True):
        super().__init__(config or make_config(model_costs))
        self.model_costs = model_costs
        self.n_open = 0
        self.n_close = 0
        self.gas_spent = 0.0
        self.slippage_spent = 0.0
        self.swap_fee_spent = 0.0

    # --- helpers
    def _set_swap_costs(self, swapped_notional: float) -> None:
        p, liq = self._global_state.price, self._global_state.liquidity
        self.slippage_pct = price_impact(swapped_notional, p, liq) if self.model_costs else 0.0
        self.slippage_spent += swapped_notional * self.slippage_pct
        self.swap_fee_spent += swapped_notional * self.pool_fee_rate

    def _open_swap_notional(self, amount: float, price_lower: float, price_upper: float) -> float:
        """Сколько USDG zap-in обменяет на WETH (повторяет формулу fractal)."""
        p = self._global_state.price
        if p <= price_lower:
            return amount
        if p >= price_upper:
            return 0.0
        sqp, sqpl, sqpu = math.sqrt(p), math.sqrt(price_lower), math.sqrt(price_upper)
        stable_f = sqp - sqpl
        vol_f = (1 / sqp - 1 / sqpu) * p
        return amount * vol_f / (stable_f + vol_f)

    # --- actions
    def action_open_position(self, amount_in_notional: float, price_lower: float, price_upper: float) -> None:
        p = self._global_state.price
        self._set_swap_costs(self._open_swap_notional(amount_in_notional, price_lower, price_upper))
        self.gas_cost_per_mint = gas_usd(C.GAS_MINT + C.GAS_SWAP, p) if self.model_costs else 0.0
        self.gas_spent += self.gas_cost_per_mint
        self.n_open += 1
        super().action_open_position(amount_in_notional, price_lower, price_upper)

    def action_close_position(self) -> None:
        p = self._global_state.price
        self._set_swap_costs(self.volatile_amount * p)
        if self.model_costs:
            self.gas_cost_per_burn = gas_usd(C.GAS_BURN + C.GAS_SWAP, p)
            self.gas_cost_per_collect = gas_usd(C.GAS_COLLECT, p)
        self.gas_spent += self.gas_cost_per_burn + self.gas_cost_per_collect
        self.n_close += 1
        super().action_close_position()

    @property
    def fees_earned_usd(self) -> float:
        """Накопленные LP-комиссии по текущей цене (fee_growth режим)."""
        return self._internal_state.fees_token1 + self._internal_state.fees_token0 * self._global_state.price
