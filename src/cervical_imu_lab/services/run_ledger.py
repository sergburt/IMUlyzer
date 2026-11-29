"""Small in-memory committed-run ledger used until persistence is connected."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator

from .models import RunMode, RunResult


class RunLedger:
    def __init__(self, max_items: int | None = 100) -> None:
        self._items: OrderedDict[str, RunResult] = OrderedDict()
        self._max_items = None if max_items is None else max(2, int(max_items))

    def commit(self, result: RunResult) -> None:
        if result.mode is not RunMode.COMMITTED:
            raise ValueError("only committed results belong in the run ledger")
        self._items[result.run_id] = result
        self._items.move_to_end(result.run_id)
        while self._max_items is not None and len(self._items) > self._max_items:
            self._items.popitem(last=False)

    def get(self, run_id: str) -> RunResult | None:
        return self._items.get(run_id)

    def latest(self) -> RunResult | None:
        return next(reversed(self._items.values()), None) if self._items else None

    def values(self) -> tuple[RunResult, ...]:
        return tuple(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[RunResult]:
        return iter(self._items.values())
