"""Conservative directional reservations. Cross-order netting is forbidden."""

from dataclasses import astuple, dataclass
from math import isfinite

from .contracts import Balance, Order, Quote


@dataclass(frozen=True)
class Limits:
    """Exposure and loss limits are fractions, order caps are USD."""

    position: float = 1
    gross: float = 1
    net: float = 1
    order: float = 100000
    outstanding: float = 100000
    loss: float = 0.1
    drawdown: float = 0.2
    stale_seconds: float = 60
    shorts: bool = False

    def __post_init__(self) -> None:
        if (
            any(not isfinite(x) or x <= 0 for x in astuple(self)[:-1])
            or type(self.shorts) is not bool
            or self.gross > 1
        ):
            raise ValueError("invalid unlevered limits")

    def check(
        self,
        account: Balance,
        positions: dict[str, float],
        marks: dict[str, float],
        quotes: dict[str, Quote],
        orders: list[Order],
        rate: float,
    ) -> str:
        """Bound every subset of unfilled orders at current marks, including fees."""
        buys = {s: 0.0 for s in marks}
        sells = buys.copy()
        for order in orders:
            s = order.asset
            value = abs(order.quantity) * marks[s]
            if not isfinite(value) or value > self.order:
                return "order"
            (buys if order.quantity > 0 else sells)[s] += value
        total = sum(buys.values()) + sum(sells.values())
        if total > self.outstanding:
            return "outstanding"
        if sum(buys.values()) + rate * total > account.cash + 1e-9:
            return "cash"
        equity = account.equity - rate * total
        if equity <= 0:
            return "insolvent"
        gross = 0.0
        for s, p in marks.items():
            base = positions.get(s, 0) * p
            if (
                sells[s]
                and sells[s] > base + 1e-10
                and (not self.shorts or not quotes[s].borrow)
            ):
                return "borrow"
            worst = max(abs(base + buys[s]), abs(base - sells[s]))
            if worst > self.position * equity + 1e-9:
                return "position"
            gross += worst
        if gross > self.gross * equity + 1e-9:
            return "gross"
        if (
            max(account.net + sum(buys.values()), -account.net + sum(sells.values()))
            > self.net * equity + 1e-9
        ):
            return "net"
        return ""
