"""FIFO next-session execution against explicit raw-share close events."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from math import copysign, isfinite

from .contracts import Balance, Event, Order, Session
from .risk import Limits


@dataclass
class Position:
    shares: float = 0
    basis: float = 0

    def apply(self, q: float, p: float) -> float:
        """Return realised dollar gain and maintain weighted average open cost."""
        old = self.shares
        self.shares += q
        if old * q >= 0:
            self.basis = (old * self.basis + q * p) / self.shares
            return 0
        gain = copysign(min(abs(old), abs(q)), old) * (p - self.basis)
        if old * self.shares <= 0:
            self.basis = p if self.shares else 0
        return gain


class Simulator:
    """Single-owner simulated broker. One complete close advances one borrow period."""

    def __init__(
        self,
        cash: float,
        limits: Limits = Limits(),
        *,
        commission_bps: float = 5,
        borrow_bps: float = 100,
        participation: float = 0.1,
    ) -> None:
        if (
            not isfinite(cash)
            or cash <= 0
            or not 0 < participation <= 1
            or not 0 <= commission_bps < 10000
            or not 0 <= borrow_bps < 10000
        ):
            raise ValueError("invalid account")
        self.initial = self.cash = self.peak = self.previous = cash
        self.limits = limits
        self.rate = commission_bps / 10000
        self.carry = borrow_bps / 10000 / 252
        self.participation = participation
        self.book: dict[str, Position] = {}
        self.marks: dict[str, float] = {}
        self.open: dict[str, Order] = {}
        self.events: list[Event] = []
        self.last: dict[str, Event] = {}
        self.terminal: set[str] = set()
        self.session: Session | None = None
        self.fees = self.borrow = self.realised = self.dividends = self.traded = 0.0
        self.paused = self.killed = False
        self.connected = self.reconciled = True
        self.alert = ""

    @property
    def now(self) -> datetime:
        if not self.session:
            raise ValueError("session required")
        return self.session.close

    def balance(self) -> Balance:
        """Current marked dollars, cumulative gains before explicit costs."""
        values = [self.marks[s] * v.shares for s, v in self.book.items()]
        net = sum(values)
        return Balance(
            self.cash,
            self.cash + net,
            sum(map(abs, values)),
            net,
            self.realised,
            sum((self.marks[s] - v.basis) * v.shares for s, v in self.book.items()),
            self.fees,
            self.borrow,
            self.dividends,
            self.traded,
        )

    def _event(
        self,
        key: str,
        state: str,
        reason: str = "",
        q: float = 0,
        p: float = 0,
        fee: float = 0,
    ) -> Event:
        event = Event(self.now, key, state, reason, q, p, fee)
        self.events.append(event)
        self.last[key] = event
        return event

    def _check(self, orders: list[Order]) -> str:
        if not self.session:
            raise ValueError("no open decision session")
        if self.killed or self.paused or not self.connected or not self.reconciled:
            return "locked"
        b = self.balance()
        if b.equity <= self.previous * (
            1 - self.limits.loss
        ) or b.equity <= self.peak * (1 - self.limits.drawdown):
            return "loss"
        for s, pos in self.book.items():
            quote = self.session.quotes[s]
            if pos.shares and quote.price is None:
                return "halt"
            if pos.shares < 0 and not quote.borrow:
                return "recall"
        for o in orders:
            if o.asset not in self.marks or self.session.quotes[o.asset].price is None:
                return "inactive"
        return self.limits.check(
            b,
            {s: v.shares for s, v in self.book.items()},
            self.marks,
            self.session.quotes,
            orders,
            self.rate,
        )

    def submit(self, order: Order) -> Event:
        """Acknowledge once at the current close. Never fill on submission."""
        if order.key in self.last:
            raise ValueError("duplicate order identity")
        reason = self._check([*self.open.values(), order])
        if reason:
            return self._event(order.key, "rejected", reason)
        self.open[order.key] = order
        return self._event(order.key, "accepted")

    def cancel(self, key: str) -> Event:
        """A late cancel returns the last state without reversing an execution."""
        if key not in self.open:
            return self.last[key]
        del self.open[key]
        return self._event(key, "cancelled")

    def replace(self, key: str, new: Order) -> Event:
        if key not in self.open or new.key in self.last:
            raise ValueError("invalid replacement")
        self.cancel(key)
        return self.submit(new)

    def kill(self) -> None:
        self.killed = True
        for key in list(self.open):
            self.cancel(key)

    def advance(self, session: Session) -> Balance:
        """Validate the entire frame before mutation. Missing or stale data disconnect."""
        self.connected = False
        t = session.close
        if (
            t.utcoffset() is None
            or (self.session and (t <= self.now or t.date() <= self.now.date()))
            or not session.quotes
            or not self.book.keys() <= session.quotes.keys()
        ):
            raise ValueError("missing or nonchronological session")
        for s, x in session.quotes.items():
            if (
                not s.strip()
                or s in self.terminal
                or not 0
                <= (t - x.observed).total_seconds()
                <= self.limits.stale_seconds
                or (x.action.settlement is not None and s not in self.book)
            ):
                raise ValueError("stale, future or invalid security observation")
        self.connected = True
        self.previous = self.balance().equity
        self.session = Session(t, session.quotes.copy())
        for s, v in self.book.items():
            charge = max(0, -v.shares) * self.marks[s] * self.carry
            self.cash -= charge
            self.borrow += charge
        for s, x in session.quotes.items():
            a = x.action
            if a.split != 1 or a.settlement is not None:
                for key, o in list(self.open.items()):
                    if o.asset == s:
                        self.cancel(key)
            if a.settlement is not None:
                pos = self.book.pop(s)
                self.cash += pos.shares * a.settlement
                if pos.shares:
                    self.realised += pos.apply(-pos.shares, a.settlement)
                del self.marks[s]
                self.terminal.add(s)
            elif x.price is not None:
                pos = self.book.setdefault(s, Position())
                pos.shares *= a.split
                pos.basis /= a.split
                self.dividends += pos.shares * a.dividend
                self.cash += pos.shares * a.dividend
                self.marks[s] = x.price
        capacity = {s: x.volume * self.participation for s, x in session.quotes.items()}
        for k, o in list(self.open.items()):
            x = session.quotes[o.asset]
            p = x.price
            if p is None:
                continue
            if o.trigger is not None:
                crossed = (p - o.trigger) * o.quantity
                if (
                    o.kind == "limit"
                    and crossed > 0
                    or o.kind == "stop"
                    and crossed < 0
                ):
                    continue
                if o.kind == "stop":
                    self.open[k] = o = replace(o, kind="market", trigger=None)
            q = copysign(min(abs(o.quantity), capacity[o.asset]), o.quantity)
            if not q:
                continue
            reason = self._check(list(self.open.values()))
            if reason:
                del self.open[k]
                self._event(k, "cancelled", reason)
                continue
            fee = abs(q * p) * self.rate
            self.realised += self.book[o.asset].apply(q, p)
            self.cash -= q * p + fee
            self.fees += fee
            self.traded += abs(q * p)
            capacity[o.asset] -= abs(q)
            if q == o.quantity:
                del self.open[k]
            else:
                self.open[k] = replace(o, quantity=o.quantity - q)
            self._event(k, "partial" if k in self.open else "filled", "", q, p, fee)
            self.alert = self._check([])
        b = self.balance()
        self.peak = max(self.peak, b.equity)
        self.alert = self._check([])
        if self.alert == "loss":
            self.paused = True
        return b
