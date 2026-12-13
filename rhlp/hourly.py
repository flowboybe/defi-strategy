"""Агрегация сырых событий пула в часовые бары формата fractal ``PoolHistory``.

Конвенция бара: метка ``t`` = КОНЕЦ часа, бар содержит события в (t-1h, t].
Так стратегия в момент ``t`` видит цену закрытия и комиссии прошедшего часа
и не заглядывает в будущее.

Колонки:
  price         — цена WETH в USDG по последнему Swap бара (close)
  open/high/low — внутричасовой диапазон цены (по пост-swap ценам)
  liquidity     — активная L пула (on-chain единицы) после последнего Swap
  volume        — объём, USDG (Σ|amount1| свопов)
  fees          — валовые комиссии свопов, USDG (до protocol fee)
  fee_growth0/1 — Σ net_fee_raw / max(L до, L после) по свопам и flash-займам: дельты
                  feeGrowthGlobal{0,1}X128 / 2**128 (как ожидает fractal)
  tvl           — (баланс WETH · price + баланс USDG) по накопленным
                  Mint/Collect/Swap/Flash/CollectProtocol
  n_swaps       — число свопов
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rhlp import config as C
from rhlp.indexer import blocks_to_time

D0, D1 = C.TOKEN0_DECIMALS, C.TOKEN1_DECIMALS
PRICE_SCALE = 10 ** (D0 - D1)
Q96 = 2.0 ** 96


def sqrtp_to_price(sqrtp: np.ndarray) -> np.ndarray:
    """sqrtPriceX96 -> цена token0 (WETH) в token1 (USDG), человеческие единицы."""
    return (sqrtp / Q96) ** 2 * PRICE_SCALE


def _protocol_share(fp: np.ndarray) -> np.ndarray:
    """feeProtocol N -> доля протокола 1/N (0 если выключено)."""
    with np.errstate(divide="ignore"):
        return np.where(fp > 0, 1.0 / np.where(fp > 0, fp, 1), 0.0)


class HourlyAggregator:
    """Потоковая агрегация по файлам-сегментам (весь датасет в память не грузится)."""

    def __init__(self, anchors: pd.DataFrame, fee_ppm: int = C.FEE_PPM):
        self.anchors = anchors
        self.fee = fee_ppm / 1_000_000
        self.fp0 = 0.0   # текущие feeProtocol0/1 (до первого SetFeeProtocol = 0)
        self.fp1 = 0.0
        self.last_price = np.nan   # переносим между сегментами
        self.last_l = np.nan
        self.parts: list[pd.DataFrame] = []

    def add(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        df = df.sort_values(["block", "log_index"]).reset_index(drop=True)
        ts = blocks_to_time(df["block"].to_numpy(dtype=float), self.anchors)
        bar = (np.ceil(ts / 3600.0) * 3600).astype("int64")
        # если событие ровно на границе часа, ceil даёт ту же метку — это (t-1h, t]
        ev = df["event"].astype(str).to_numpy()

        # --- состояние feeProtocol (ffill по строкам, перенос между сегментами)
        is_sfp = ev == "set_fee_protocol"
        fp0 = pd.Series(np.where(is_sfp, df["paid0"], np.nan)).ffill().fillna(self.fp0).to_numpy()
        fp1 = pd.Series(np.where(is_sfp, df["paid1"], np.nan)).ffill().fillna(self.fp1).to_numpy()
        self.fp0, self.fp1 = float(fp0[-1]), float(fp1[-1])
        share0, share1 = _protocol_share(fp0), _protocol_share(fp1)

        a0 = df["amount0"].fillna(0).to_numpy()
        a1 = df["amount1"].fillna(0).to_numpy()
        liq = df["liquidity"].to_numpy()
        is_swap = ev == "swap"
        price = np.where(is_swap | (ev == "initialize"), sqrtp_to_price(df["sqrt_price_x96"].to_numpy()), np.nan)

        # --- комиссии свопов: платятся с входящей стороны (положительная сумма)
        fee0_gross = np.where(is_swap & (a0 > 0), a0 * self.fee, 0.0)
        fee1_gross = np.where(is_swap & (a1 > 0), a1 * self.fee, 0.0)
        # flash: paid0/1 — уплаченная комиссия
        is_flash = ev == "flash"
        fee0_gross = fee0_gross + np.where(is_flash, df["paid0"].fillna(0).to_numpy(), 0.0)
        fee1_gross = fee1_gross + np.where(is_flash, df["paid1"].fillna(0).to_numpy(), 0.0)
        fee0_net = fee0_gross * (1 - share0)
        fee1_net = fee1_gross * (1 - share1)
        # L для flash — последняя известная L свопа
        l_eff = pd.Series(np.where(is_swap, liq, np.nan)).ffill().fillna(self.last_l).to_numpy()
        # Своп может уйти сквозь тики туда, где ликвидности почти нет (28.08.2026 одна сделка на 1571 WETH
        # уменьшила L в 3500 раз и в том же блоке была выкуплена обратно). Событие содержит лишь L ПОСЛЕ
        # свопа; деление на неё приписало бы LP фантомный доход. Берём большую из L до и после —
        # это доход позиции в рабочем диапазоне, с погрешностью ~1 % в меньшую сторону.
        l_prev = np.concatenate(([self.last_l], l_eff[:-1]))
        l_fee = np.fmax(l_prev, l_eff)
        with np.errstate(divide="ignore", invalid="ignore"):
            g0 = np.where((fee0_net > 0) & (l_fee > 0), fee0_net / l_fee, 0.0)
            g1 = np.where((fee1_net > 0) & (l_fee > 0), fee1_net / l_fee, 0.0)

        # --- изменения балансов пула (raw)
        sign = np.select(
            [ev == "mint", ev == "swap", ev == "collect", ev == "collect_protocol"],
            [1.0, 1.0, -1.0, -1.0], default=0.0)
        d0 = sign * a0 + np.where(is_flash, df["paid0"].fillna(0).to_numpy(), 0.0)
        d1 = sign * a1 + np.where(is_flash, df["paid1"].fillna(0).to_numpy(), 0.0)

        price_ff = pd.Series(price).ffill().fillna(self.last_price).to_numpy()
        self.last_price, self.last_l = float(price_ff[-1]), float(l_eff[-1])
        fee_usd = fee0_gross / 10**D0 * np.nan_to_num(price_ff) + fee1_gross / 10**D1

        frame = pd.DataFrame({
            "bar": bar,
            "price": price,
            "liq": np.where(is_swap, liq, np.nan),
            "volume": np.where(is_swap, np.abs(a1) / 10**D1, 0.0),
            "fees": fee_usd,
            "fee_growth0": g0,
            "fee_growth1": g1,
            "d0": d0,
            "d1": d1,
            "n_swaps": is_swap.astype(int),
        })
        g = frame.groupby("bar", sort=True)
        part = pd.DataFrame({
            "open": g["price"].first(),
            "high": g["price"].max(),
            "low": g["price"].min(),
            "close": g["price"].last(),
            "liquidity": g["liq"].last(),
            "volume": g["volume"].sum(),
            "fees": g["fees"].sum(),
            "fee_growth0": g["fee_growth0"].sum(),
            "fee_growth1": g["fee_growth1"].sum(),
            "d0": g["d0"].sum(),
            "d1": g["d1"].sum(),
            "n_swaps": g["n_swaps"].sum(),
        })
        self.parts.append(part)

    def result(self, end_ts: int) -> pd.DataFrame:
        raw = pd.concat(self.parts)
        # бары на стыке сегментов могут повторяться — склеиваем корректно
        g = raw.groupby(level=0, sort=True)
        h = pd.DataFrame({
            "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
            "close": g["close"].last(), "liquidity": g["liquidity"].last(),
            "volume": g["volume"].sum(), "fees": g["fees"].sum(),
            "fee_growth0": g["fee_growth0"].sum(), "fee_growth1": g["fee_growth1"].sum(),
            "d0": g["d0"].sum(), "d1": g["d1"].sum(), "n_swaps": g["n_swaps"].sum(),
        })
        grid = np.arange(h.index.min(), end_ts + 1, 3600, dtype="int64")
        h = h.reindex(grid)
        for c in ("volume", "fees", "fee_growth0", "fee_growth1", "d0", "d1", "n_swaps"):
            h[c] = h[c].fillna(0.0)
        h["price"] = h["close"].ffill()
        for c in ("open", "high", "low"):
            h[c] = h[c].fillna(h["price"])
        h["close"] = h["price"]
        h["liquidity"] = h["liquidity"].ffill()
        h["balance0"] = h["d0"].cumsum() / 10**D0
        h["balance1"] = h["d1"].cumsum() / 10**D1
        h["tvl"] = h["balance0"] * h["price"] + h["balance1"]
        h["n_swaps"] = h["n_swaps"].astype(int)
        h.index = pd.to_datetime(h.index, unit="s", utc=True)
        h.index.name = "time"
        return h.drop(columns=["d0", "d1"])


def build_hourly(logs_dir: Path, anchors: pd.DataFrame, end_ts: int) -> pd.DataFrame:
    agg = HourlyAggregator(anchors)
    for f in sorted(logs_dir.glob("logs_*.parquet")):
        agg.add(pd.read_parquet(f))
    return agg.result(end_ts)
