"""A hard dollar cap shared by every process that spends from it.

The ledger is a JSON-lines file under a lock. A call first reserves the most it can cost
(its input plus its max_tokens of output); a reservation that would pass the cap is
refused, so the cap holds whatever several runs do at once. After the call the reservation
is replaced by what the API reported.
"""
from __future__ import annotations

import fcntl
import json
import time
import uuid
from pathlib import Path

# USD per million tokens: input, output, cache write (5 min), cache read; list prices 2026-11.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.10),
}


class BudgetError(RuntimeError):
    """The next call could pass the cap."""


def usage_usd(model: str, usage) -> float:
    i, o, w, r = PRICES[model]
    return (int(usage.input_tokens) * i + int(usage.output_tokens) * o
            + int(getattr(usage, "cache_creation_input_tokens", 0) or 0) * w
            + int(getattr(usage, "cache_read_input_tokens", 0) or 0) * r) / 1e6


class Budget:
    def __init__(self, path, cap_usd: float):
        self.path = Path(path)
        self.cap = float(cap_usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rows(self, f):
        f.seek(0)
        return [json.loads(x) for x in f.read().splitlines() if x.strip()]

    @staticmethod
    def _total(rows, what=None) -> float:
        done = {r["id"]: r for r in rows}          # the last line for an id stands
        return sum(r["usd"] for r in done.values() if what is None or r["what"] == what)

    def _locked(self, fn):
        with self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return fn(f)

    def spent(self, what=None) -> float:
        return self._locked(lambda f: self._total(self._rows(f), what))

    def reserve(self, what: str, usd: float) -> str:
        def go(f):
            total = self._total(self._rows(f))
            if total + usd > self.cap:
                raise BudgetError(f"{what}: up to ${usd:.2f} more would pass the ${self.cap:.2f} cap (${total:.2f} spent or reserved)")
            rid = uuid.uuid4().hex
            f.write(json.dumps({"id": rid, "what": what, "usd": usd, "state": "reserved", "time": time.strftime("%H:%M:%S")}) + "\n")
            return rid
        return self._locked(go)

    def settle(self, rid: str, what: str, model: str, usage) -> float:
        usd = usage_usd(model, usage) if usage is not None else 0.0
        row = {"id": rid, "what": what, "usd": usd, "state": "spent", "model": model, "time": time.strftime("%H:%M:%S")}
        if usage is not None:
            row.update(input=int(usage.input_tokens), output=int(usage.output_tokens),
                       cache_write=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
                       cache_read=int(getattr(usage, "cache_read_input_tokens", 0) or 0))
        self._locked(lambda f: f.write(json.dumps(row) + "\n"))
        return usd
