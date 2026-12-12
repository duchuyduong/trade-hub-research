"""Chronological model selection and exploratory dependence-aware uncertainty."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .engine import Costs, Strategy, backtest, metrics, validate_prices


def paired_block_bootstrap(
    strategy: pd.Series,
    benchmark: pd.Series,
    *,
    block: int = 10,
    draws: int = 1_000,
    seed: int = 42,
    sessions: int = 252,
) -> dict[str, float]:
    """Circular paired block bootstrap of arithmetic annualised mean excess return.

    Resample aligned daily decimal differences in circular session blocks.
    Truncate the final block to preserve sample length. Report the annual
    arithmetic spread and its 2.5 and 97.5 percentile endpoints. The
    one-sided p-value uses centered differences under a zero-mean null. These
    are exploratory approximations, not evidence of executable alpha.
    """
    if not strategy.index.equals(benchmark.index):
        raise ValueError("strategy and benchmark must have identical dates")
    x = (strategy - benchmark).to_numpy(dtype=float)
    n = len(x)
    if not 2 <= block <= n or draws < 100 or sessions < 1 or not np.isfinite(x).all():
        raise ValueError("invalid bootstrap data or settings")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sampled = x[idx].mean(axis=1)
    observed = float(x.mean())
    lower, upper = np.quantile(sampled * sessions, [0.025, 0.975])
    p = (1 + int(np.count_nonzero(sampled - observed >= observed))) / (draws + 1)
    return {
        "annual_mean_excess": observed * sessions,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "p_positive": float(p),
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm family-wise adjustment; valid for arbitrary dependence of valid p-values."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must be finite in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    )
    return adjusted.tolist()


def candidate_grid(spec: Strategy) -> tuple[Strategy, ...]:
    """Small predeclared candidate grid, never adapted to test outcomes."""
    if spec.kind == "buy_hold":
        return (spec,)
    return (
        spec,
        replace(spec, lookback=max(2, spec.lookback // 2)),
        replace(spec, rebalance=max(1, spec.rebalance // 2)),
    )


def walk_forward(
    prices: pd.DataFrame,
    specs: Sequence[Strategy],
    costs: Costs = Costs(),
    *,
    train_sessions: int = 252,
    test_sessions: int = 63,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select fixed grid by trailing training Sharpe; evaluate next disjoint fold.

    Both train and test are independently initialized at cash. Training-only
    selection and rolling history are causal, but fold returns do not represent
    one continuous live account. No incomplete final fold is included. Keep a
    separate untouched dataset for confirmatory research after this exercise.
    """
    p = validate_prices(prices)
    if (
        train_sessions < 20
        or test_sessions < 20
        or not specs
        or len({s.kind for s in specs}) != len(specs)
    ):
        raise ValueError("invalid walk-forward configuration")
    grids = [candidate_grid(s) for s in specs]
    warmup = max(s.lookback + s.skip + 1 for grid in grids for s in grid)
    first = warmup + train_sessions
    if first + test_sessions > len(p):
        raise ValueError("insufficient observations for a complete walk-forward fold")
    folds: list[dict[str, object]] = []
    trials: list[dict[str, object]] = []
    for fold, test_start in enumerate(
        range(first, len(p) - test_sessions + 1, test_sessions)
    ):
        train_start = test_start - train_sessions
        test_end = test_start + test_sessions
        for grid in grids:
            scores = []
            for candidate_id, spec in enumerate(grid):
                result = backtest(p, spec, costs, start=train_start, end=test_start)
                m = metrics(result, costs.sessions)
                score = m["sharpe"]
                scores.append(float(score) if score is not None else -np.inf)
                trials.append(
                    {
                        "fold": fold,
                        "candidate_id": candidate_id,
                        **asdict(spec),
                        "train_start": p.index[train_start],
                        "train_end": p.index[test_start - 1],
                        **m,
                    }
                )
            winner = int(np.argmax(scores))
            spec = grid[winner]
            result = backtest(p, spec, costs, start=test_start, end=test_end)
            folds.append(
                {
                    "fold": fold,
                    "selected_candidate": winner,
                    **asdict(spec),
                    "train_sharpe": scores[winner]
                    if np.isfinite(scores[winner])
                    else None,
                    "train_end": p.index[test_start - 1],
                    "test_start": p.index[test_start],
                    "test_end": p.index[test_end - 1],
                    **metrics(result, costs.sessions),
                }
            )
    return pd.DataFrame(folds), pd.DataFrame(trials)
