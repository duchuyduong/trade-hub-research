"""Dynamic-universe research simulation with explicit halted and terminal states.

All input sessions are exchange-calendar sessions supplied by the researcher.
Stable security IDs, not ticker names, identify columns. Adjusted closes represent
cumulative total-return marks; terminal returns must be relative to the last mark
and exclude any distributions already represented there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Result, Strategy, target_weights

STATES = {"not_listed", "active", "halted", "delisted", "retired"}
TRANSITIONS = {
    "not_listed": {"not_listed", "active"},
    "active": {"active", "halted", "delisted"},
    "halted": {"halted", "active", "delisted"},
    "delisted": {"retired"},
    "retired": {"retired"},
}


@dataclass(frozen=True)
class MarketTape:
    """Aligned session matrices with explicit data gaps and terminal settlements.

    `member` is eligibility as known at each close, `borrow` is locate availability
    at execution, and `dollar_volume` is unadjusted traded dollar volume. The only
    allowed absent close is an explicit non-active state, not an unknown data gap.
    """

    close: pd.DataFrame
    dollar_volume: pd.DataFrame
    state: pd.DataFrame
    member: pd.DataFrame
    borrow: pd.DataFrame
    delist_return: pd.DataFrame

    def validate(self) -> None:
        """Reject misaligned calendars, illegal state transitions and ambiguous payoffs."""
        p = self.close
        if (
            not isinstance(p.index, pd.DatetimeIndex)
            or p.index.tz is not None
            or len(p) < 2
            or p.shape[1] < 1
            or p.index.hasnans
            or not p.index.is_unique
            or not p.index.is_monotonic_increasing
            or not p.index.equals(p.index.normalize())
            or not p.columns.is_unique
            or any(not isinstance(c, str) or not c.strip() for c in p.columns)
        ):
            raise ValueError("invalid session calendar or security IDs")
        for frame in (
            self.dollar_volume,
            self.state,
            self.member,
            self.borrow,
            self.delist_return,
        ):
            if not frame.index.equals(p.index) or not frame.columns.equals(p.columns):
                raise ValueError("market tape matrices must have identical axes")
        s = self.state.to_numpy()
        if not set(s.ravel()).issubset(STATES):
            raise ValueError("unknown session state")
        for column in s.T:
            if column[0] not in {"not_listed", "active", "halted"}:
                raise ValueError("terminal state without prior listing")
            for a, b in zip(column[:-1], column[1:]):
                if b not in TRANSITIONS[a]:
                    raise ValueError(f"invalid security lifecycle: {a} -> {b}")
        active = s == "active"
        terminal = s == "delisted"
        prices = p.to_numpy(dtype=float)
        vol = self.dollar_volume.to_numpy(dtype=float)
        payoff = self.delist_return.to_numpy(dtype=float)
        if (
            not np.isfinite(prices[active]).all()
            or (prices[active] <= 0).any()
            or not np.isnan(prices[~active]).all()
        ):
            raise ValueError(
                "active sessions require positive prices; inactive states require absent prices"
            )
        if (
            not np.isfinite(vol[active]).all()
            or (vol[active] < 0).any()
            or not np.isnan(vol[~active]).all()
        ):
            raise ValueError("invalid traded dollar volume")
        if (
            not np.isfinite(payoff[terminal]).all()
            or (payoff[terminal] < -1).any()
            or not np.isnan(payoff[~terminal]).all()
        ):
            raise ValueError(
                "terminal state requires explicit return >= -100% and no double-counted bar"
            )
        for flag in (self.member, self.borrow):
            if (
                any(not pd.api.types.is_bool_dtype(dtype) for dtype in flag.dtypes)
                or flag.isna().any().any()
            ):
                raise ValueError("eligibility and borrow flags must be boolean")
        listed = active | (s == "halted")
        if (self.member.to_numpy(dtype=bool) & ~listed).any() or (
            self.borrow.to_numpy(dtype=bool) & ~active
        ).any():
            raise ValueError(
                "invalid membership or borrow status outside tradable/listed states"
            )


@dataclass(frozen=True)
class Execution:
    """Fractional-dollar execution approximation with ex-ante ADV and locate constraints."""

    trade_bps: float = 5.0
    impact_bps: float = 20.0
    borrow_bps: float = 100.0
    participation: float = 0.02
    gross_cap: float = 1.0
    adv_window: int = 20
    min_adv_sessions: int = 5
    min_adv: float = 100_000.0
    sessions: int = 252

    def __post_init__(self) -> None:
        if any(
            type(value) is not int
            for value in (self.adv_window, self.min_adv_sessions, self.sessions)
        ):
            raise ValueError("execution session counts must be integers")
        values = (self.trade_bps, self.impact_bps, self.borrow_bps, self.min_adv)
        if (
            not all(np.isfinite(x) and x >= 0 for x in values)
            or self.trade_bps + self.impact_bps >= 10000
            or not 0 < self.participation <= 1
            or not 0 < self.gross_cap <= 1
            or not 1 <= self.min_adv_sessions <= self.adv_window
            or self.sessions < 1
        ):
            raise ValueError("invalid execution configuration")


Signal = Callable[[pd.DataFrame, pd.Timestamp, Strategy], pd.Series]


def price_signal(
    history: pd.DataFrame, _as_of: pd.Timestamp, strategy: Strategy
) -> pd.Series:
    """Adapt the existing strategy library to the eligible causal history window."""
    return target_weights(history, strategy)


def simulate(
    tape: MarketTape,
    strategy: Strategy,
    execution: Execution = Execution(),
    *,
    start: int | None = None,
    end: int | None = None,
    initial_equity: float = 100_000.0,
    signal: Signal = price_signal,
    history_required: int | None = None,
) -> Result:
    """Execute signals at the following close, with capacity and lifecycle controls.

    Missing active observations are errors. Halted positions retain their last
    explicit mark (stale valuation, not a trade). Delistings settle signed exposure
    at an explicit terminal payoff. Reductions precede openings. Partial fills are
    not chased unless the next scheduled signal or a mandatory exit requests them.
    Gross target is capped; drift/halts can cause a reported actual cap breach.
    No broker, real shares, margin calls, financing interest or live orders.
    """
    tape.validate()
    p = tape.close
    required = (
        history_required
        if history_required is not None
        else (
            1 if strategy.kind == "buy_hold" else strategy.lookback + strategy.skip + 1
        )
    )
    start = max(1, required) if start is None else start
    end = len(p) if end is None else end
    if not (
        required >= 1
        and max(1, required) <= start < end <= len(p)
        and np.isfinite(initial_equity)
        and initial_equity > 0
    ):
        raise ValueError("invalid dynamic simulation interval")
    prices = p.to_numpy(dtype=float)
    observed_volume = tape.dollar_volume.to_numpy(dtype=float)
    states = tape.state.to_numpy()
    members = tape.member.to_numpy(dtype=bool)
    locates = tape.borrow.to_numpy(dtype=bool)
    payoffs = tape.delist_return.to_numpy(dtype=float)
    adv = (
        tape.dollar_volume.rolling(
            execution.adv_window, min_periods=execution.min_adv_sessions
        )
        .mean()
        .shift(1)
        .to_numpy()
    )
    size = p.shape[1]
    marks = np.full(size, np.nan)
    positions = np.zeros(size)
    cash = previous = float(initial_equity)
    rows, weights, trades = [], [], []
    for t in range(end):
        active = states[t] == "active"
        terminal = states[t] == "delisted"
        valid = active & np.isfinite(marks)
        if t < start:
            marks[active] = prices[t, active]
            continue
        borrow_cost = float(
            -np.minimum(positions, 0).sum()
            * execution.borrow_bps
            / 10000
            / execution.sessions
        )
        cash -= borrow_cost
        positions[valid] *= prices[t, valid] / marks[valid]
        marks[active] = prices[t, active]
        cash += float((positions[terminal] * (1 + payoffs[t, terminal])).sum())
        positions[terminal] = 0
        pre = float(cash + positions.sum())
        if pre <= 0 or not np.isfinite(pre):
            raise ValueError(f"portfolio insolvent at {p.index[t]}")
        desired = positions.copy()
        rebalance = t == start or (
            strategy.kind != "buy_hold" and (t - start) % strategy.rebalance == 0
        )
        eligible = members[t - 1] & np.isfinite(prices[t - required : t]).all(axis=0)
        eligible &= np.isfinite(adv[t]) & (adv[t] >= execution.min_adv)
        if rebalance:
            desired[:] = 0
            if eligible.any():
                history = p.iloc[:t, eligible].copy()
                allocation = signal(history, p.index[t - 1], strategy).reindex(
                    history.columns
                )
                w = allocation.to_numpy(dtype=float)
                if not np.isfinite(w).all() or np.abs(w).sum() > 1 + 1e-10:
                    raise ValueError("invalid signal weight vector")
                desired[eligible] = w * min(previous, pre) * execution.gross_cap
        # Membership exits and revoked locates are mandatory reduction requests,
        # not permission to execute at a stale or missing price.
        desired[~members[t - 1] | ~members[t]] = 0
        desired[~locates[t] & (desired < 0)] = 0
        capacity = np.where(
            active & np.isfinite(adv[t]),
            # Lagged ADV plans orders; realised volume bounds possible fills.
            # This is an execution feasibility check, never a signal input.
            np.minimum(np.maximum(adv[t], 0), observed_volume[t])
            * execution.participation,
            0.0,
        )
        delta = np.zeros(size)
        fee = 0.0

        def fill(i: int, amount: float) -> None:
            nonlocal cash, fee
            if amount == 0:
                return
            rate = (
                execution.trade_bps
                + execution.impact_bps * np.sqrt(abs(amount) / adv[t, i])
            ) / 10000
            cost = abs(amount) * rate
            cash -= amount + cost
            positions[i] += amount
            delta[i] += amount
            capacity[i] = max(0, capacity[i] - abs(amount))
            fee += cost

        # Reduce existing exposures first (including the closing leg of flips).
        for i in range(size):
            old = positions[i]
            if old == 0 or capacity[i] <= 0:
                continue
            retained = (
                np.sign(old) * min(abs(old), abs(desired[i]))
                if old * desired[i] > 0
                else 0.0
            )
            change = retained - old
            fill(i, float(np.sign(change) * min(abs(change), capacity[i])))
        # Proportionally allocate new exposures so column order does not allocate scarce risk.
        opening = desired - positions
        opening[(positions * opening < 0) | ~active] = 0
        opening[(opening < 0) & ~locates[t]] = 0
        opening[~members[t - 1] | ~members[t]] = 0
        opening = np.sign(opening) * np.minimum(np.abs(opening), capacity)
        gross_budget = max(
            0.0,
            execution.gross_cap * (cash + positions.sum()) - np.abs(positions).sum(),
        )
        max_rate = (
            execution.trade_bps
            + execution.impact_bps * np.sqrt(execution.participation)
        ) / 10000
        requested = np.abs(opening).sum()
        scale = (
            min(1.0, gross_budget / (requested * (1 + execution.gross_cap * max_rate)))
            if requested
            else 0.0
        )
        for i, amount in enumerate(opening * scale):
            fill(i, float(amount))
        equity = float(cash + positions.sum())
        if equity <= 0 or not np.isfinite(equity):
            raise ValueError("portfolio insolvent after execution")
        gross = float(np.abs(positions).sum() / equity)
        rows.append(
            (
                equity,
                equity / previous - 1,
                cash,
                float(np.abs(delta).sum() / pre),
                fee,
                borrow_cost,
                gross,
                float(positions.sum() / equity),
                float(np.abs(positions[states[t] == "halted"]).sum() / equity),
                float(np.abs(desired - positions).sum()),
                max(0.0, gross - execution.gross_cap),
                float(np.abs(positions[(positions < 0) & ~locates[t]]).sum() / equity),
            )
        )
        weights.append(positions.copy() / equity)
        trades.append(delta.copy())
        previous = equity
    columns = [
        "equity",
        "return",
        "cash",
        "turnover",
        "trade_cost",
        "borrow_cost",
        "gross",
        "net",
        "stale_gross",
        "unfilled_notional",
        "gross_cap_breach",
        "unlocated_short_gross",
    ]
    idx = p.index[start:end]
    return Result(
        pd.DataFrame(rows, index=idx, columns=columns),
        pd.DataFrame(weights, index=idx, columns=p.columns),
        pd.DataFrame(trades, index=idx, columns=p.columns),
        initial_equity,
    )
