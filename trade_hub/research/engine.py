"""Close-to-next-close, self-financing portfolio simulation on adjusted prices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .allocations import beta_neutral, equal_risk_contribution, minimum_variance

Kind = Literal[
    "buy_hold",
    "momentum",
    "fip_long",
    "fip_short",
    "fip_combined",
    "mean_reversion",
    "trend",
    "low_volatility",
    "minimum_variance",
    "risk_parity",
    "beta_neutral_momentum",
    "momentum_long",
    "momentum_short",
    "fip_momentum",
]
KINDS = (
    "buy_hold",
    "momentum",
    "fip_long",
    "fip_short",
    "fip_combined",
    "mean_reversion",
    "trend",
    "low_volatility",
    "minimum_variance",
    "risk_parity",
    "beta_neutral_momentum",
    "momentum_long",
    "momentum_short",
    "fip_momentum",
)


@dataclass(frozen=True)
class Strategy:
    """Immutable research configuration in trading sessions.

    ``lookback`` defines formation returns, ``skip`` excludes recent bars,
    ``holdings`` limits ranked sleeves, and ``rebalance`` sets the interval.
    Covariance allocation and trend proxies can use all eligible names.
    See docs/strategy-reference.md for each exact rule and its limitations.
    """

    kind: Kind
    lookback: int = 252
    skip: int = 21
    holdings: int = 5
    rebalance: int = 21

    def __post_init__(self) -> None:
        if any(
            type(value) is not int
            for value in (self.lookback, self.skip, self.holdings, self.rebalance)
        ):
            raise ValueError("strategy session counts and holdings must be integers")
        if self.kind not in KINDS or self.lookback < 2 or self.skip < 0:
            raise ValueError("invalid signal parameters")
        if self.holdings < 1 or self.rebalance < 1:
            raise ValueError("holdings and rebalance must be positive")


@dataclass(frozen=True)
class Costs:
    """One-way trading cost and annualised short borrow cost in basis points."""

    trade_bps: float = 5.0
    borrow_bps: float = 100.0
    sessions: int = 252

    def __post_init__(self) -> None:
        if not (0 <= self.trade_bps < 10000 and 0 <= self.borrow_bps < 10000):
            raise ValueError("costs must be finite and in [0, 10000) bps")
        if type(self.sessions) is not int or self.sessions < 1:
            raise ValueError("sessions must be positive")


@dataclass(frozen=True)
class Result:
    """Daily accounting and signed dollar trades; weights are post-trade."""

    daily: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    initial_equity: float


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Reject incomplete panels rather than silently filling unknown prices."""
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is not None:
        raise ValueError("use timezone-naive session dates")
    if (
        len(prices) < 2
        or prices.shape[1] < 1
        or prices.index.hasnans
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
        or not prices.index.equals(prices.index.normalize())
    ):
        raise ValueError("require unique, increasing daily session dates")
    if not prices.columns.is_unique or any(
        not isinstance(s, str) or not s.strip() for s in prices.columns
    ):
        raise ValueError("require unique, nonempty symbol names")
    p = prices.astype(float).sort_index(axis=1)
    if not np.isfinite(p.to_numpy()).all() or (p <= 0).any().any():
        raise ValueError(
            "all adjusted prices must be finite and positive; no missing bars"
        )
    return p


def target_weights(history: pd.DataFrame, strategy: Strategy) -> pd.Series:
    """Map causal formation-window prices into target signed portfolio weights.

    The input contains only information available at the decision close. The
    ``lookback`` window uses L+1 closes for L simple returns and ``skip``
    excludes the most recent decision-time bars. This routine returns zero
    targets until sufficient history is available, except for buy-and-hold.

    Momentum and reversal rank cumulative formation returns. FIP filters
    additionally use sign(momentum) * (negative_days - positive_days) / L;
    zero-return days count in L but neither signed count. Ranked long/short
    sleeves are equal dollar-weighted; covariance and beta-based strategies
    delegate to trade_hub.research.allocations. All rules and exceptions are
    listed in docs/strategy-reference.md, with equations in docs/mathematics.md.

    Targets express desired fractional *wealth-unit* exposure and are not
    executable order promises, borrow locates or independently verified alpha.
    """
    w = pd.Series(0.0, index=history.columns, dtype=float)
    if strategy.kind == "buy_hold":
        return w + 1 / len(w)
    stop = len(history) - strategy.skip
    begin = stop - strategy.lookback - 1
    if begin < 0:
        return w
    p = history.iloc[begin:stop]
    r = p.pct_change(fill_method=None).iloc[1:]
    cumulative = p.iloc[-1] / p.iloc[0] - 1
    if strategy.kind == "minimum_variance":
        return minimum_variance(r)
    if strategy.kind == "risk_parity":
        return equal_risk_contribution(r)
    if strategy.kind == "trend":
        selected = cumulative[cumulative > 0].index
        if len(selected):
            w.loc[selected] = 1 / len(selected)
        return w
    if strategy.kind == "low_volatility":
        selected = r.std(ddof=1).sort_values(kind="stable").index[: strategy.holdings]
        w.loc[selected] = 1 / len(selected)
        return w
    if strategy.kind.startswith("fip_"):
        discreteness = pd.Series(np.sign(cumulative), index=cumulative.index) * (
            (r < 0).mean() - (r > 0).mean()
        )
        long_score = discreteness
        short_score = discreteness
        if strategy.kind == "fip_momentum":
            # Equal-rank combination of continuity and directional return magnitude.
            long_score = discreteness.rank(pct=True) + cumulative.rank(
                ascending=False, pct=True
            )
            short_score = discreteness.rank(pct=True) + cumulative.rank(pct=True)
        longs = (
            long_score[(cumulative > 0) & (discreteness < 0)]
            .sort_values(kind="stable")
            .index[: strategy.holdings]
        )
        shorts = (
            short_score[(cumulative < 0) & (discreteness < 0)]
            .sort_values(kind="stable")
            .index[: strategy.holdings]
        )
        if strategy.kind == "fip_long":
            if len(longs):
                w.loc[longs] = 1 / len(longs)
            return w
        if strategy.kind == "fip_short":
            if len(shorts):
                w.loc[shorts] = -1 / len(shorts)
            return w
    else:
        if strategy.kind in ("momentum_long", "momentum_short"):
            selected = cumulative.sort_values(
                ascending=strategy.kind == "momentum_short", kind="stable"
            ).index[: strategy.holdings]
            sign = 1 if strategy.kind == "momentum_long" else -1
            w.loc[selected] = sign / len(selected)
            return w
        score = -cumulative if strategy.kind == "mean_reversion" else cumulative
        ranked = score.sort_values(ascending=False, kind="stable").index
        k = min(strategy.holdings, len(ranked) // 2)
        if not k or score.nunique() < 2:
            return w
        longs, shorts = ranked[:k], ranked[-k:]
    if len(longs) and len(shorts):
        w.loc[longs] = 0.5 / len(longs)
        w.loc[shorts] = -0.5 / len(shorts)
    if strategy.kind == "beta_neutral_momentum":
        return beta_neutral(w, r)
    return w


def _trade(
    pre: float, holdings: np.ndarray, target: np.ndarray, fee: float
) -> tuple[np.ndarray, float]:
    """Return post-fee dollar positions and cost at a decimal one-way fee.

    The residual E + fee * ||E target - holdings||_1 - pre increases strictly
    for unit gross or less. Affordable liquidation brackets its zero on [0, pre]."""
    if pre <= 0 or fee * np.abs(holdings).sum() >= pre:
        raise ValueError("portfolio insolvent or liquidation cost exceeds equity")
    if fee == 0:
        return pre * target, 0.0
    low, high = 0.0, pre
    for _ in range(60):
        mid = (low + high) / 2
        if mid + fee * np.abs(mid * target - holdings).sum() > pre:
            high = mid
        else:
            low = mid
    after = (low + high) / 2
    new = after * target
    return new, float(fee * np.abs(new - holdings).sum())


def backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    costs: Costs = Costs(),
    *,
    initial_equity: float = 100_000.0,
    start: int | None = None,
    end: int | None = None,
) -> Result:
    """Simulate a fixed strategy. Start inclusive, end exclusive, integer sessions.

    Observe through close t-1; trade at close t; new exposure first earns t to
    t+1 returns. Hold signed dollar positions between trades; cash earns zero.
    Adjusted-close execution is a research approximation, not an execution model.
    """
    p = validate_prices(prices)
    minimum = (
        1 if strategy.kind == "buy_hold" else strategy.lookback + strategy.skip + 1
    )
    start = minimum if start is None else start
    end = len(p) if end is None else end
    if (
        not np.isfinite(initial_equity)
        or initial_equity <= 0
        or not minimum <= start < end <= len(p)
    ):
        raise ValueError("invalid equity or evaluation interval / insufficient warm-up")
    values = p.to_numpy()
    cash = float(initial_equity)
    positions = np.zeros(p.shape[1])
    previous = cash
    rows, weights, trades = [], [], []
    for t in range(start, end):
        borrow = float(
            -np.minimum(positions, 0).sum() * costs.borrow_bps / 10000 / costs.sessions
        )
        cash -= borrow
        positions *= values[t] / values[t - 1]
        pre = float(cash + positions.sum())
        if not np.isfinite(pre) or pre <= 0:
            raise ValueError(f"portfolio insolvent at {p.index[t]}")
        delta = np.zeros_like(positions)
        fee = 0.0
        rebalance = t == start or (
            strategy.kind != "buy_hold" and (t - start) % strategy.rebalance == 0
        )
        if rebalance:
            target = target_weights(p.iloc[:t], strategy).to_numpy()
            if not np.isfinite(target).all() or np.abs(target).sum() > 1 + 1e-12:
                raise ValueError("invalid target weights")
            new, fee = _trade(pre, positions, target, costs.trade_bps / 10000)
            delta = new - positions
            cash -= float(delta.sum()) + fee
            positions = new
        equity = float(cash + positions.sum())
        if equity <= 0 or not np.isfinite(equity):
            raise ValueError("portfolio insolvent after trading")
        rows.append(
            (
                equity,
                equity / previous - 1,
                cash,
                float(np.abs(delta).sum() / pre),
                fee,
                borrow,
                float(np.abs(positions).sum() / equity),
                float(positions.sum() / equity),
            )
        )
        weights.append(positions / equity)
        trades.append(delta)
        previous = equity
    index = p.index[start:end]
    columns = [
        "equity",
        "return",
        "cash",
        "turnover",
        "trade_cost",
        "borrow_cost",
        "gross",
        "net",
    ]
    return Result(
        pd.DataFrame(rows, index=index, columns=columns),
        pd.DataFrame(weights, index=index, columns=p.columns),
        pd.DataFrame(trades, index=index, columns=p.columns),
        initial_equity,
    )


def metrics(result: Result, sessions: int = 252) -> dict[str, float | int | None]:
    """Arithmetic annualised Sharpe (zero cash rate), geometric CAGR, drawdown."""
    if type(sessions) is not int or sessions < 1 or result.daily.empty:
        raise ValueError(
            "metrics require observations and positive integer annualisation"
        )
    d = result.daily
    r = d["return"]
    ratio = float(d["equity"].iloc[-1] / result.initial_equity)
    equity = np.r_[result.initial_equity, d["equity"].to_numpy()]
    vol = float(r.std(ddof=1) * np.sqrt(sessions)) if len(r) > 1 else None
    return {
        "sessions": len(r),
        "total_return": ratio - 1,
        "cagr": ratio ** (sessions / len(r)) - 1,
        "annual_volatility": vol,
        "sharpe": float(r.mean() * sessions / vol) if vol and vol > 0 else None,
        "max_drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
        "turnover": float(d["turnover"].sum()),
        "trade_cost": float(d["trade_cost"].sum()),
        "borrow_cost": float(d["borrow_cost"].sum()),
    }
