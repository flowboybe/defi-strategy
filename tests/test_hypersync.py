import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhlp import hypersync  # noqa: E402
from rhlp.indexer import TOPICS, first_missing_block  # noqa: E402

SWAP = next(t for t, name in TOPICS.items() if name == "swap")


def _word(x: int) -> str:
    return f"{x % 2**256:064x}"


def _swap(block: int, index: int) -> dict:
    data = "0x" + "".join(_word(v) for v in (-10**15, 2 * 10**6, 3 * 10**24, 10**13, -201946))
    return {"block_number": block, "log_index": index, "data": data,
            "topic0": SWAP, "topic1": "0x" + _word(1), "topic2": "0x" + _word(2), "topic3": None}


class FakeHyperSync(hypersync.HyperSync):
    """Отдаёт по 100 блоков за ответ, как сервер, который упёрся в лимит времени."""

    def __init__(self, logs):
        super().__init__("http://fake", "token")
        self.logs = logs
        self.calls = 0

    def _query(self, body):
        self.calls += 1
        lo, hi = body["from_block"], min(body["from_block"] + 100, body["to_block"])
        part = [lg for lg in self.logs if lo <= lg["block_number"] < hi]
        blocks = [{"number": b, "timestamp": hex(1000 + b)} for b in sorted({lg["block_number"] for lg in part})]
        return {"data": [{"logs": part, "blocks": blocks}] if part else [], "next_block": hi}


def test_pagination_has_no_gaps_or_duplicates(tmp_path):
    logs = [_swap(b, i) for b in (0, 99, 100, 250, 499, 500) for i in (0, 1)]
    hs = FakeHyperSync(logs)
    hypersync.fetch_all(hs, "0xpool", 0, 499, tmp_path, segment_blocks=250, workers=2)

    df = pd.concat([pd.read_parquet(f) for f in sorted((tmp_path / "logs").glob("*.parquet"))])
    assert list(df["block"]) == [0, 0, 99, 99, 100, 100, 250, 250, 499, 499]    # блок 500 вне диапазона
    assert not df.duplicated(["block", "log_index"]).any()
    assert df["amount0"].iloc[0] == -1e15 and df["tick"].iloc[0] == -201946

    anchors = pd.read_parquet(tmp_path / "block_times.parquet")
    assert anchors["block"].min() == 0 and anchors["block"].max() == 499
    assert (anchors["timestamp"] == anchors["block"] + 1000).all()

    calls = hs.calls
    hypersync.fetch_all(hs, "0xpool", 0, 499, tmp_path, segment_blocks=250, workers=2)
    assert hs.calls == calls                                                      # готовые сегменты пропущены


def test_bad_token_fails_at_once_without_leaking_it(monkeypatch):
    class Resp:
        status_code, text, headers = 403, "forbidden", {}

    class Session:
        def post(self, *a, **k):
            return Resp()

    monkeypatch.setattr(hypersync, "_session", Session)
    with pytest.raises(hypersync.HyperSyncError) as e:
        hypersync.HyperSync("http://x", "secret-token").fetch("0xpool", 0, 10)
    assert "secret-token" not in str(e.value)


def test_rate_limit_is_waited_out_not_counted_as_failure(monkeypatch):
    class Resp:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {"x-ratelimit-reset": "7"}, ""

        def json(self):
            return {"data": [], "next_block": 11}

    answers = [Resp(429)] * 50 + [Resp(200)]
    waits = []

    class Session:
        def post(self, *a, **k):
            return answers.pop(0)

    monkeypatch.setattr(hypersync, "_session", Session)
    monkeypatch.setattr(hypersync.time, "sleep", waits.append)
    assert hypersync.HyperSync("http://x", "t", max_retries=3).fetch("0xpool", 0, 10) == ([], {})
    assert len(waits) == 50 and min(waits) >= 7


def test_first_missing_block_finds_gap_for_any_segment_size(tmp_path):
    for a, b in ((0, 99), (100, 149), (200, 299)):
        (tmp_path / f"logs_{a:010d}_{b:010d}.parquet").touch()
    assert first_missing_block(tmp_path, 0, 149) is None
    assert first_missing_block(tmp_path, 0, 299) == 150
    assert first_missing_block(tmp_path, 0, 400) == 150
