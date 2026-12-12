"""Numerically controlled, long-only covariance allocations and beta projection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Array = NDArray[np.float64]


def shrunk_covariance(returns: pd.DataFrame, shrinkage: float = 0.2) -> Array:
    """Shrink sample covariance toward its diagonal; add a tiny relative ridge."""
    if not 0 <= shrinkage <= 1 or len(returns) < 2 or returns.shape[1] < 1:
        raise ValueError("invalid covariance input")
    r = returns.to_numpy(dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("non-finite returns")
    cov = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
    diag = np.diag(np.diag(cov))
    cov = (1 - shrinkage) * cov + shrinkage * diag
    scale = max(float(np.trace(cov) / len(cov)), 1e-16)
    return cov + np.eye(len(cov)) * (scale * 1e-8)


def project_simplex(values: Array) -> Array:
    """Euclidean projection onto {w >= 0, sum(w) = 1}."""
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("expected a nonempty finite vector")
    ranked = np.sort(values)[::-1]
    cumulative = np.cumsum(ranked) - 1
    valid = np.flatnonzero(ranked - cumulative / np.arange(1, len(ranked) + 1) > 0)
    rho = int(valid[-1])
    return np.maximum(values - cumulative[rho] / (rho + 1), 0)


def minimum_variance(returns: pd.DataFrame) -> pd.Series:
    """Return simplex weights indexed by asset for daily decimal returns.

    Scaling by the largest eigenvalue sets the gradient step for half-variance.
    Stop below 1e-10 maximum weight change or raise after 20,000 iterations."""
    cov = shrunk_covariance(returns)
    cov /= np.linalg.eigvalsh(cov)[-1]
    w = np.full(len(cov), 1 / len(cov))
    for _ in range(20_000):
        updated = project_simplex(w - cov @ w)
        if np.max(np.abs(updated - w)) < 1e-10:
            return pd.Series(updated, index=returns.columns)
        w = updated
    raise RuntimeError("minimum-variance projected gradient did not converge")


def equal_risk_contribution(returns: pd.DataFrame) -> pd.Series:
    """Long-only equal risk budgets via cyclic coordinate minimisation.

    Solve 0.5*x'C*x - sum(b_i*log(x_i)); normalise the positive solution.
    Choose the algebraically equivalent quadratic root that avoids cancellation.
    Require maximum fractional budget error below 1e-9 within 5,000 sweeps.
    Return unit-sum asset weights or raise RuntimeError on exhaustion.
    """
    cov = shrunk_covariance(returns)
    cov /= np.linalg.eigvalsh(cov)[-1]
    budgets = np.full(len(cov), 1 / len(cov))
    x = np.sqrt(budgets / np.diag(cov))
    for _ in range(5_000):
        for i in range(len(x)):
            a = cov[i, i]
            c = float(cov[i] @ x - a * x[i])
            root = np.sqrt(c * c + 4 * a * budgets[i])
            x[i] = 2 * budgets[i] / (root + c) if c >= 0 else (root - c) / (2 * a)
        w = x / x.sum()
        contribution = w * (cov @ w)
        if np.max(np.abs(contribution / contribution.sum() - budgets)) < 1e-9:
            return pd.Series(w, index=returns.columns)
    raise RuntimeError("equal-risk-contribution solver did not converge")


def market_betas(returns: pd.DataFrame) -> pd.Series | None:
    """Estimate betas to an equal-weight in-universe return proxy, not SPY."""
    x = returns.to_numpy(dtype=float)
    if len(returns) < 2 or returns.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("betas require at least two finite return observations")
    market = x.mean(axis=1)
    market -= market.mean()
    denom = float(market @ market)
    if denom <= 1e-16:
        return None
    centered = x - x.mean(axis=0)
    return pd.Series(market @ centered / denom, index=returns.columns)


def beta_neutral(weights: pd.Series, returns: pd.DataFrame) -> pd.Series:
    """Project onto dollar- and estimated-beta-neutral constraints; cap gross at 1."""
    if not weights.index.equals(returns.columns):
        raise ValueError("weights and returns must be aligned")
    raw = weights.to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("weights must be finite")
    betas = market_betas(returns)
    if betas is None:
        return weights * 0
    a = np.vstack((np.ones(len(weights)), betas.to_numpy()))
    projected = raw - a.T @ np.linalg.pinv(a @ a.T) @ (a @ raw)
    gross = float(np.abs(projected).sum())
    if gross < 1e-10:
        return weights * 0
    result = projected / gross
    if np.max(np.abs(a @ result)) > 1e-7:
        raise RuntimeError("beta-neutral projection failed numerical constraint")
    return pd.Series(result, index=weights.index)
