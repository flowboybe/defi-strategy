"""Константы пула и сети: Uniswap V3 WETH/USDG 0.01% на Robinhood Chain.

Все адреса проверены on-chain (eth_call fee/token0/token1/tickSpacing/factory)
и событием PoolCreated фабрики Uniswap V3.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Мини-загрузчик .env (KEY=VALUE), чтобы не тянуть зависимость."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

PUBLIC_RPC_URL = "https://rpc.mainnet.chain.robinhood.com"
# RPC_URL — ключевой провайдер (Alchemy и т.п.) из .env: заголовки блоков (batch) и eth_call.
RPC_URL = os.environ.get("RPC_URL", PUBLIC_RPC_URL)
RPC_BATCH = int(os.environ.get("RPC_BATCH", "5"))      # публичный RPC режет batch > 5
# LOGS_RPC_URL — для eth_getLogs. Бесплатный Alchemy даёт лишь 10 блоков на запрос,
# публичный RPC — до 10M блоков / 10k логов, но с жёстким rate limit (троттлинг в rhlp.rpc).
LOGS_RPC_URL = os.environ.get("LOGS_RPC_URL", PUBLIC_RPC_URL)
CHAIN_ID = 4663
# Envio HyperSync — быстрая выгрузка логов. Без ключа 01_fetch_logs.py работает через RPC (несколько часов).
HYPERSYNC_URL = f"https://{CHAIN_ID}.hypersync.xyz"
# из кабинета Envio часто копируют ссылку вида https://.../<ключ> — берём её последнюю часть
ENVIO_API_TOKEN = os.environ.get("ENVIO_API_TOKEN", "").rstrip("/").rsplit("/", 1)[-1]

UNISWAP_V3_FACTORY = "0x1f7d7550b1b028f7571e69a784071f0205fd2efa"
POOL = "0x52e65b17fb6e5ba00ed806f37afcd2daa50271ca"
POOL_CREATED_BLOCK = 1_506_281          # 2026-07-02 20:51:08 UTC

TOKEN0 = "0x0bd7d308f8e1639fab988df18a8011f41eacad73"   # WETH
TOKEN1 = "0x5fc5360d0400a0fd4f2af552add042d716f1d168"   # USDG (Global Dollar)
TOKEN0_SYMBOL, TOKEN1_SYMBOL = "WETH", "USDG"
TOKEN0_DECIMALS = 18
TOKEN1_DECIMALS = 6

FEE_PPM = 100                 # 0.01 %
POOL_FEE_RATE = FEE_PPM / 1_000_000
TICK_SPACING = 1

# Фиксированный конец выборки — для воспроизводимости.
DATA_END = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)

# Разбиение на режимы (решение авторов: Jul–Sep калибровка / Oct–Dec тест).
# Первые 7 суток после запуска пула (03.07–10.07) — только прогрев оценки волатильности.
DATA_START = datetime(2026, 7, 3, tzinfo=timezone.utc)
IN_SAMPLE = (datetime(2026, 7, 10, tzinfo=timezone.utc), datetime(2026, 10, 1, tzinfo=timezone.utc))
OUT_OF_SAMPLE = (datetime(2026, 10, 1, tzinfo=timezone.utc), DATA_END)
WARMUP_HOURS = 7 * 24

# --- Издержки исполнения (замерено по receipts mint/collect/swap, 2026-12-09)
GAS_PRICE_GWEI = 0.02          # effectiveGasPrice ~0.0200–0.0203 gwei, L1-часть пренебрежима
GAS_MINT = 600_000             # mint через NonfungiblePositionManager (медиана выборки 0.35–1.1M)
GAS_BURN = 250_000             # decreaseLiquidity
GAS_COLLECT = 150_000          # collect
GAS_SWAP = 250_000             # zap-своп при входе/выходе
MAX_SLIPPAGE = 0.5             # верхняя отсечка модели price impact

INITIAL_BALANCE = 1_000_000.0  # USDG
