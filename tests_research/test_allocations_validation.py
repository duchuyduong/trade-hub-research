"""Portfolio optimality, beta constraints and chronological selection tests."""

import numpy as np
import pandas as pd
import pytest

from trade_hub.research.__main__ import synthetic_prices
from trade_hub.research.allocations import (
    beta_neutral,
    equal_risk_contribution,
    market_betas,
    minimum_variance,
    shrunk_covariance,
)
from trade_hub.research.engine import Costs, Strategy
from trade_hub.research.validation import (
    holm_adjust,
    paired_block_bootstrap,
    walk_forward,
)


def sample_returns() -> pd.DataFrame:
    rng = np.random.default_rng(100)
    return pd.DataFrame(
        rng.normal(size=(250, 4)) * [0.005, 0.01, 0.02, 0.03], columns=list("ABCD")
    )


def test_minimum_variance_feasible_and_improves_objective() -> None:
    r = sample_returns()
    cov = shrunk_covariance(r)
    w = minimum_variance(r).to_numpy()
    equal = np.full(4, 0.25)
    assert w.sum() == pytest.approx(1)
    assert np.min(w) >= 0
    assert w @ cov @ w < equal @ cov @ equal


def test_risk_parity_balances_risk_contributions() -> None:
    r = sample_returns()
    cov = shrunk_covariance(r)
    w = equal_risk_contribution(r).to_numpy()
    contribution = w * (cov @ w)
    np.testing.assert_allclose(
        contribution / contribution.sum(), np.full(4, 0.25), atol=1e-8
    )
    assert w.sum() == pytest.approx(1)


def test_beta_neutral_constraints() -> None:
    r = sample_returns()
    raw = pd.Series([0.5, 0, 0, -0.5], index=r.columns)
    w = beta_neutral(raw, r)
    beta = market_betas(r)
    assert beta is not None
    assert w.sum() == pytest.approx(0, abs=1e-8)
    assert w @ beta == pytest.approx(0, abs=1e-8)
    assert w.abs().sum() == pytest.approx(1)


def test_bootstrap_reproducible_and_holm_monotonic() -> None:
    benchmark = pd.Series(np.zeros(100))
    strategy = pd.Series(np.full(100, 0.001))
    a = paired_block_bootstrap(strategy, benchmark)
    assert a == paired_block_bootstrap(strategy, benchmark)
    assert a["annual_mean_excess"] == pytest.approx(0.252)
    assert a["ci_lower"] == pytest.approx(0.252)
    assert a["p_positive"] == pytest.approx(1 / 1001)
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_walk_forward_never_uses_test_prices_for_selection() -> None:
    p = synthetic_prices()
    spec = Strategy("momentum", lookback=60, skip=0, holdings=2)
    a, trials = walk_forward(
        p, [spec], Costs(5, 100), train_sessions=100, test_sessions=63
    )
    first_start = a.test_start.iloc[0]
    modified = p.copy()
    modified.loc[first_start:] *= 1.03
    b, btrials = walk_forward(
        modified, [spec], Costs(5, 100), train_sessions=100, test_sessions=63
    )
    assert a.selected_candidate.iloc[0] == b.selected_candidate.iloc[0]
    pd.testing.assert_frame_equal(trials[trials.fold == 0], btrials[btrials.fold == 0])
    assert (a.train_end < a.test_start).all()
    assert (a.test_end.iloc[:-1].to_numpy() < a.test_start.iloc[1:].to_numpy()).all()


def test_daily_shrinkage_and_beta_projection_against_least_squares() -> None:
    r = sample_returns()
    x = r.to_numpy()
    centered = x - x.mean(axis=0)
    sample = centered.T @ centered / (len(x) - 1)
    expected = sample.copy()
    expected[~np.eye(4, dtype=bool)] *= 0.8
    expected += np.eye(4) * np.trace(sample) * 1e-8 / 4
    np.testing.assert_allclose(shrunk_covariance(r), expected, atol=1e-16)

    # Remove fitted intercept and beta components via two independent OLS fits.
    ones = np.ones(len(x))
    slopes = np.linalg.lstsq(np.column_stack((ones, x.mean(axis=1))), x, rcond=None)[0][
        1
    ]
    design = np.column_stack((np.ones(4), slopes))
    raw = pd.Series([0.5, 0, 0, -0.5], index=r.columns)
    residual = raw - design @ np.linalg.lstsq(design, raw, rcond=None)[0]
    np.testing.assert_allclose(
        beta_neutral(raw, r), residual / residual.abs().sum(), atol=1e-12
    )


def test_circular_bootstrap_against_scalar_blocks_and_holm_reference() -> None:
    from statsmodels.stats.multitest import multipletests

    # Binary fractions keep the centred-null equality boundary exact.
    x = np.array([4, -2, 3, -5, 6, -1, 2, -3]) / 1024
    baseline = pd.Series(np.arange(8) / 512)
    result = paired_block_bootstrap(baseline + x, baseline, block=3, draws=200, seed=71)
    rng = np.random.default_rng(71)
    means = []
    for _ in range(200):
        path = []
        while len(path) < len(x):
            start = int(rng.integers(len(x)))
            path.extend(x[(start + j) % len(x)] for j in range(3))
        means.append(sum(path[: len(x)]) / len(x))
    assert result["ci_lower"] == pytest.approx(np.percentile(means, 2.5) * 252)
    assert result["ci_upper"] == pytest.approx(np.percentile(means, 97.5) * 252)
    assert result["p_positive"] == pytest.approx(
        (1 + sum(m >= 2 * x.mean() for m in means)) / 201
    )
    family = [0.6, 0.04, 0.04, 0.001, 1.0, 0.2]
    np.testing.assert_allclose(
        holm_adjust(family), multipletests(family, method="holm")[1]
    )
