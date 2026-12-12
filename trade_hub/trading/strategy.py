"""Causal target generation shared by offline paper accounts and comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..research.engine import Strategy, target_weights, validate_prices
from ..research.fundamentals import FilingBook, accrual_signal
from .contracts import Order
from .engine import Simulator


@dataclass(frozen=True)
class Target:
    as_of: datetime
    weights: dict[str, float]


def decide(
    history: pd.DataFrame,
    at: datetime,
    spec: Strategy,
    *,
    proxy: str = "",
    book: FilingBook | None = None,
) -> Target:
    """Require the last supplied session to be the actual decision date."""
    p = validate_prices(history)
    if at.utcoffset() is None or p.index[-1].date() != at.date():
        raise ValueError("decision date mismatch")
    if proxy:
        if proxy not in ("sta", "snoa") or book is None:
            raise ValueError("verified filing book required")
        w = accrual_signal(book, "sta" if proxy == "sta" else "snoa")(
            p, p.index[-1], spec
        )
    else:
        w = target_weights(p, spec)
    return Target(at, {str(k): float(v) for k, v in w.items()})


def plan(b: Simulator, target: Target, allocation: float) -> list[Order]:
    """Size at known marks with explicit capital reserve. No assumed sale proceeds."""
    if (
        not 0 < allocation <= 1
        or target.as_of != b.now
        or target.weights.keys() != b.book.keys()
        or not sum(abs(x) for x in target.weights.values()) <= 1 + 1e-10
    ):
        raise ValueError("invalid target")
    budget = allocation * b.balance().equity
    result = []
    for s, w in sorted(target.weights.items()):
        q = w * budget / b.marks[s] - b.book[s].shares
        if abs(q) > 1e-10:
            result.append(Order(f"{b.now.isoformat()}/{s}", s, q))
    return sorted(result, key=lambda o: o.quantity)
