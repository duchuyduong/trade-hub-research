"""Factor-adjusted performance with Newey-West heteroskedasticity/autocorrelation correction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def factor_regression(
    returns: pd.Series, factors: pd.DataFrame, *, lags: int = 5, sessions: int = 252
) -> dict[str, float]:
    """Regress daily excess account returns on aligned decimal factor returns.

    Regressors are Mkt-RF, SMB and HML; RF is subtracted from the account
    return, including for dollar-neutral portfolios. The intercept and standard
    error are annualised arithmetically. HAC t-statistics are asymptotic and
    descriptive; these are not trading signals or a claim of executable alpha.
    """
    names = ["Mkt-RF", "SMB", "HML", "RF"]
    if (
        list(factors.columns) != names
        or not returns.index.equals(factors.index)
        or not returns.index.is_unique
    ):
        raise ValueError(
            "require aligned unique dates and exact three-factor plus RF schema"
        )
    n = len(returns)
    if (
        type(lags) is not int
        or type(sessions) is not int
        or not 0 <= lags < n
        or n < 20
        or sessions < 1
    ):
        raise ValueError("insufficient data or invalid HAC lag")
    x = np.column_stack((np.ones(n), factors[names[:-1]].to_numpy(dtype=float)))
    y = (returns - factors["RF"]).to_numpy(dtype=float)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.linalg.matrix_rank(x) != x.shape[1]
    ):
        raise ValueError("nonfinite or rank-deficient factor data")
    # QR avoids the squared condition number of an explicit (X'X)^-1.
    q, triangular = np.linalg.qr(x, mode="reduced")
    coefficients = np.linalg.solve(triangular, q.T @ y)
    residual = y - x @ coefficients
    influence = np.linalg.solve(triangular, q.T).T
    scores = influence * residual[:, None]
    meat = scores.T @ scores
    for k in range(1, lags + 1):
        cross = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lags + 1)) * (cross + cross.T)
    variance = meat * n / (n - x.shape[1])
    se = float(np.sqrt(max(0.0, variance[0, 0])))
    alpha = float(coefficients[0])
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "annual_alpha": alpha * sessions,
        "annual_alpha_se_hac": se * sessions,
        "alpha_t_hac": alpha / se if se > 1e-15 else float("nan"),
        "market_beta": float(coefficients[1]),
        "size_beta": float(coefficients[2]),
        "value_beta": float(coefficients[3]),
        "r_squared": 1 - float(residual @ residual) / total if total else float("nan"),
    }
