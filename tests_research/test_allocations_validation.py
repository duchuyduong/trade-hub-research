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
