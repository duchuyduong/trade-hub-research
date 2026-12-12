"""Independent share ledger and expanded stock-study account diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trade_hub.research.engine import (
    Costs,
    Result,
    Strategy,
    metrics,
    target_weights,
    validate_prices,
)


def piecewise_equity(
    before: float, marked: np.ndarray, weights: np.ndarray, fee: float
) -> float:
    """Solve the fee equation analytically within its piecewise-linear regions.

    Unlike the dollar engine's bisection, enumerate trade-sign breakpoints h_i/w_i.
    Within each region the equation has one affine root. Gross weights <= 1 and
    fee < 1 ensure a strictly increasing equation and a unique solvent root.
    """
    if (
        marked.ndim != 1
        or marked.shape != weights.shape
        or not np.isfinite(marked).all()
        or not np.isfinite(weights).all()
        or np.abs(weights).sum() > 1 + 1e-12
    ):
        raise ValueError("finite aligned positions and gross weight <= 1 required")
    if (
        not np.isfinite(before)
        or before <= 0
        or not 0 <= fee < 1
        or fee * np.abs(marked).sum() >= before
    ):
        raise ValueError("insolvent fee equation")
    points = [0.0, before]
    for h, w in zip(marked, weights):
        if w and 0 < h / w < before:
            points.append(float(h / w))
    points = sorted(set(points))
    for low, high in zip(points[:-1], points[1:]):
        signs = np.sign((low + high) / 2 * weights - marked)
        root = (before + fee * float(signs @ marked)) / (
            1 + fee * float(signs @ weights)
        )
        if low - 1e-9 <= root <= high + 1e-9:
            if not np.isclose(
                root + fee * np.abs(root * weights - marked).sum(),
                before,
                rtol=1e-12,
                atol=1e-8,
            ):
                raise ArithmeticError("independent fee root residual")
            return float(root)
    raise ArithmeticError("no solvent fee root")


def share_ledger(
    prices: pd.DataFrame,
    spec: Strategy,
    costs: Costs,
    start: int,
    end: int,
    *,
    initial: float = 100_000.0,
) -> pd.DataFrame:
    """Units-times-price cash accounting; shares, not dollar positions, persist.

    Targets deliberately share the maintained signal implementation. This is an
    independent accounting/execution oracle, not independent signal validation.
    """
    p = validate_prices(prices)
    shares = np.zeros(p.shape[1])
    cash = initial
    rows = []
    values = p.to_numpy()
    previous = initial
    for t in range(start, end):
        prior = shares * values[t - 1]
        borrow = (
            sum(-float(h) for h in prior if h < 0)
            * costs.borrow_bps
            / 10_000
            / costs.sessions
        )
        cash -= borrow
        marked = shares * values[t]
        before = float(cash + marked.sum())
        fee = 0.0
        if t == start or (
            spec.kind != "buy_hold" and (t - start) % spec.rebalance == 0
        ):
            w = target_weights(p.iloc[:t], spec).to_numpy()
            after = piecewise_equity(before, marked, w, costs.trade_bps / 10_000)
            new = after * w / values[t]
            fee = float(
                costs.trade_bps / 10_000 * np.abs((new - shares) * values[t]).sum()
            )
            cash -= float(((new - shares) * values[t]).sum()) + fee
            shares = new
        equity = float(cash + (shares * values[t]).sum())
        rows.append((equity, equity / previous - 1, cash, fee, borrow))
        previous = equity
    return pd.DataFrame(
        rows,
        index=p.index[start:end],
        columns=["equity", "return", "cash", "trade_cost", "borrow_cost"],
    )


def verify_account(result: Result, reference: pd.DataFrame) -> dict[str, float]:
    """Compare every daily account field, failing on any material disagreement."""
    fields = list(reference.columns)
    actual = result.daily[fields]
    if not actual.index.equals(reference.index):
        raise ValueError("independent accounting calendar mismatch")
    np.testing.assert_allclose(
        actual.to_numpy(), reference.to_numpy(), rtol=2e-10, atol=1e-6
    )
    return {
        f"max_absolute_{field}_error": float(
            (actual[field] - reference[field]).abs().max()
        )
        for field in fields
    }


def stock_metrics(
    result: Result, risk_free: pd.Series
) -> dict[str, float | int | None]:
    """Add zero-MAR Sortino, RF-excess Sharpe and actual drifted exposures.

    Downside RMS divides by ALL sessions, including nonnegative returns. Costs
    are nominal cumulative dollars in a 100,000 initial account, not percentages.
    Cash and short-sale proceeds earn zero; RF is an evaluation comparator only.
    """
    r = result.daily["return"]
    if not r.index.equals(risk_free.index) or not np.isfinite(risk_free).all():
        raise ValueError("complete aligned risk-free observations required")
    downside = float(np.sqrt(np.mean(np.minimum(r.to_numpy(), 0) ** 2)))
    excess = r - risk_free
    deviation = float(excess.std(ddof=1))
    return {
        **metrics(result),
        "sortino_zero_mar": float(r.mean() * np.sqrt(252) / downside)
        if downside > 0
        else None,
        "sharpe_rf_excess": float(excess.mean() * np.sqrt(252) / deviation)
        if deviation > 0
        else None,
        "mean_gross": float(result.daily.gross.mean()),
        "max_gross": float(result.daily.gross.max()),
        "mean_net": float(result.daily.net.mean()),
        "annual_turnover": float(result.daily.turnover.sum() * 252 / len(r)),
    }
