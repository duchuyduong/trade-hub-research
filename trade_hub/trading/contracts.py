"""Immutable, timezone-aware trading messages. All notionals are USD."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Literal, Protocol


@dataclass(frozen=True)
class Contract:
    security_id: str
    symbol: str
    currency: str = "USD"

    def __post_init__(self) -> None:
        if (
            not self.security_id.strip()
            or not self.symbol.strip()
            or self.currency != "USD"
        ):
            raise ValueError("require stable ID and USD symbol")


@dataclass(frozen=True)
class Action:
    """New shares per old, cash per new share, or final cash per old share."""

    split: float = 1
    dividend: float = 0
    settlement: float | None = None

    def __post_init__(self) -> None:
        if (
            not isfinite(self.split)
            or self.split <= 0
            or not isfinite(self.dividend)
            or self.dividend < 0
            or (
                self.settlement is not None
                and (
                    not isfinite(self.settlement)
                    or self.settlement < 0
                    or self.split != 1
                    or self.dividend != 0
                )
            )
        ):
            raise ValueError("ambiguous action")


@dataclass(frozen=True)
class Quote:
    """A supplied raw price and available share volume. None denotes explicit halt or settlement."""

    price: float | None
    volume: float
    observed: datetime
    borrow: bool = False
    action: Action = Action()

    def __post_init__(self) -> None:
        if (
            self.observed.utcoffset() is None
            or not isfinite(self.volume)
            or self.volume < 0
            or type(self.borrow) is not bool
        ):
            raise ValueError("invalid observation")
        if self.price is None:
            if (
                self.volume
                or self.borrow
                or self.action.split != 1
                or self.action.dividend
            ):
                raise ValueError("invalid inactive observation")
        elif (
            self.price <= 0
            or not isfinite(self.price)
            or self.action.settlement is not None
        ):
            raise ValueError("invalid price")


@dataclass(frozen=True)
class Session:
    """One supplied close per trading date, including every tracked ID."""

    close: datetime
    quotes: dict[str, Quote]


class Feed(Protocol):
    async def next_session(self) -> Session: ...


@dataclass(frozen=True)
class Order:
    """Signed shares. Trigger is the absolute limit or stop price in dollars."""

    key: str
    asset: str
    quantity: float
    kind: Literal["market", "limit", "stop"] = "market"
    trigger: float | None = None

    def __post_init__(self) -> None:
        if (
            not self.key.strip()
            or not self.asset.strip()
            or not isfinite(self.quantity)
            or self.quantity == 0
            or self.kind not in ("market", "limit", "stop")
            or (self.kind == "market") != (self.trigger is None)
            or (
                self.trigger is not None
                and (not isfinite(self.trigger) or self.trigger <= 0)
            )
        ):
            raise ValueError("invalid order")


@dataclass(frozen=True)
class Event:
    at: datetime
    key: str
    state: str
    reason: str = ""
    shares: float = 0
    price: float = 0
    fee: float = 0


@dataclass(frozen=True)
class Balance:
    cash: float
    equity: float
    gross: float
    net: float
    realised: float
    unrealised: float
    fees: float
    borrow: float
    dividends: float
    traded: float


class Broker(Protocol):
    def submit(self, order: Order) -> Event: ...
    def cancel(self, key: str) -> Event: ...
