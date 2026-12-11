"""Шаг 4. Out-of-sample бэктест откалиброванных стратегий, сравнение с бэйзлайнами, графики.

    python scripts/04_backtest.py

Берёт results/best_params.json (шаг 3), гоняет все стратегии на in-sample и
out-of-sample (01.10–09.12.2026), считает метрики с издержками и без
(gross: model_costs=False) и сохраняет таблицы и рисунки в results/.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhlp import config as C  # noqa: E402
from rhlp.backtest import load_hourly  # noqa: E402
from rhlp.experiments import evaluate, position_ranges, split  # noqa: E402

OUT = ROOT / "results"
FIG = OUT / "figures"
ORDER = ["adaptive", "tau_baseline", "v3_passive", "v2_full_range", "hodl"]
LABELS = {"adaptive": "Adaptive τ-reset (наша)", "tau_baseline": "τ-reset (fractal baseline)",
          "v3_passive": "V3 passive", "v2_full_range": "V2 (full range)", "hodl": "Buy & hold 50/50"}
COLS = ["net_pnl", "accumulated_return", "apy", "cagr", "sharpe", "sortino", "max_drawdown", "ann_vol",
        "fees_earned", "swap_fees_paid", "slippage_paid", "gas_paid", "total_costs", "n_rebalances", "turnover"]


def run_period(hourly, period, best, tag):
    df, warmup = split(hourly, period)
    navs, rows, strats = {}, [], {}
    for kind in ORDER:
        params = best.get(kind, {})
        nav, m, s = evaluate(kind, params, df, warmup, return_strategy=True)
        _, g = evaluate(kind, params, df, warmup, model_costs=False)
        m["gross_apy"], m["gross_sharpe"] = g["apy"], g["sharpe"]
        navs[kind], strats[kind] = nav, s
        rows.append(m)
    table = pd.DataFrame(rows).set_index("strategy").loc[ORDER]
    table[COLS + ["gross_apy", "gross_sharpe"]].to_csv(OUT / f"metrics_{tag}.csv")
    pd.DataFrame(navs).to_csv(OUT / f"nav_{tag}.csv")
    return df, table, navs, strats


def fig_nav(navs, tag, title):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k in ORDER:
        ax.plot(navs[k].index, navs[k] / C.INITIAL_BALANCE, label=LABELS[k], lw=1.6 if k == "adaptive" else 1.1)
    ax.axhline(1, color="grey", lw=0.6, ls=":")
    ax.set_ylabel("NAV / начальный капитал")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"nav_{tag}.png", dpi=160)
    plt.close(fig)


def fig_ranges(df, strats, tag):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for ax, k in zip(axes, ["tau_baseline", "adaptive"]):
        r = position_ranges(strats[k])
        ax.plot(df.index, df["price"], color="black", lw=0.7, label="цена WETH, USDG")
        ax.fill_between(r.index, r["lower"], r["upper"], color="tab:blue", alpha=0.25, step="post", label="диапазон LP")
        ax.set_title(f"{LABELS[k]}: ребалансировок {strats[k].get_entity('UNISWAP_V3').n_close}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / f"ranges_{tag}.png", dpi=160)
    plt.close(fig)


def fig_costs(table, tag):
    t = table.loc[[k for k in ORDER if k != "hodl"]]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(x - 0.3, t["fees_earned"] / 1e3, 0.2, label="заработанные LP-комиссии")
    ax.bar(x - 0.1, -t["slippage_paid"] / 1e3, 0.2, label="price impact")
    ax.bar(x + 0.1, -t["swap_fees_paid"] / 1e3, 0.2, label="swap fee")
    ax.bar(x + 0.3, t["net_pnl"] / 1e3, 0.2, label="net PnL")
    ax.set_xticks(x, [LABELS[k] for k in t.index], fontsize=7)
    ax.set_ylabel("тыс. USDG")
    ax.axhline(0, color="black", lw=0.6)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / f"costs_{tag}.png", dpi=160)
    plt.close(fig)


def fig_calibration():
    cal = pd.read_csv(OUT / "calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    b = cal[cal.strategy == "tau_baseline"].sort_values("param_TAU")
    axes[0].plot(b["param_TAU"], b["sharpe"], marker="o")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("τ, тиков")
    axes[0].set_ylabel("Sharpe (in-sample)")
    axes[0].set_title("Baseline τ-reset", fontsize=9)
    axes[0].grid(alpha=0.3)
    a = cal[cal.strategy == "adaptive"]
    piv = a.groupby(["param_K", "param_DELAY"])["sharpe"].max().unstack()
    im = axes[1].imshow(piv.values, aspect="auto", cmap="viridis", origin="lower")
    axes[1].set_xticks(range(piv.shape[1]), piv.columns)
    axes[1].set_yticks(range(piv.shape[0]), piv.index)
    axes[1].set_xlabel("DELAY, ч")
    axes[1].set_ylabel("K")
    axes[1].set_title("Adaptive: max Sharpe по H, HALFLIFE", fontsize=9)
    fig.colorbar(im, ax=axes[1])
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=160)
    plt.close(fig)


def fig_data(hourly):
    h = hourly[hourly.index > pd.Timestamp(C.DATA_START)]
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True)
    axes[0].plot(h.index, h["price"], lw=0.7)
    axes[0].set_ylabel("WETH, USDG")
    axes[1].plot(h["volume"].resample("1D").sum() / 1e6, lw=0.9)
    axes[1].set_ylabel("объём, $M/сут")
    axes[2].plot(h.index, h["tvl"] / 1e6, lw=0.9)
    axes[2].set_ylabel("TVL, $M")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.axvline(pd.Timestamp(C.OUT_OF_SAMPLE[0]), color="red", ls="--", lw=0.8)
    axes[0].set_title("Uniswap V3 WETH/USDG 0.01 %, Robinhood Chain (красная линия — начало OOS)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "data_overview.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    best = json.loads((OUT / "best_params.json").read_text())["params"]
    hourly = load_hourly()
    fig_data(hourly)
    fig_calibration()
    for tag, period, title in [("is", C.IN_SAMPLE, "In-sample (10.07–30.09.2026)"),
                               ("oos", C.OUT_OF_SAMPLE, "Out-of-sample (01.10–09.12.2026)")]:
        df, table, navs, strats = run_period(hourly, period, best, tag)
        fig_nav(navs, tag, title)
        fig_ranges(df, strats, tag)
        fig_costs(table, tag)
        with pd.option_context("display.float_format", "{:,.4f}".format, "display.width", 200):
            print(f"\n=== {title} ===")
            print(table[["net_pnl", "apy", "sharpe", "max_drawdown", "fees_earned", "total_costs",
                         "n_rebalances", "gross_apy"]].to_string())


if __name__ == "__main__":
    main()
