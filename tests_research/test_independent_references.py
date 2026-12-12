"""Independent share accounting, analytical optimisation and external HAC oracles.

These tests intentionally do not reuse the production fee solver, cash ledger,
portfolio optimiser or HAC implementation. Artificial inputs are not evidence of
empirical alpha. Hypothesis uses deterministic examples for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq, minimize
from statsmodels.stats.sandwich_covariance import cov_hac

from trade_hub.research.__main__ import strategies, synthetic_prices
from trade_hub.research.allocations import (
    equal_risk_contribution,
    minimum_variance,
    shrunk_covariance,
)
from trade_hub.research.engine import Costs, Strategy, backtest, metrics, target_weights
from trade_hub.research.factor_model import factor_regression
from trade_hub.research.market import Execution, MarketTape, simulate


def share_reference(prices, spec, costs, start, end, initial=100_000):
    """Independent units-times-price ledger with SciPy's bracketed root solver.

    Signal selection is shared deliberately: this tests execution/accounting.
    Signal definitions have separate hand-calculated and causality fixtures.
    """
    shares = np.zeros(prices.shape[1])
    cash = float(initial)
    records = []
    for t in range(start, end):
        prior_value = shares * prices.iloc[t - 1].to_numpy()
        borrow = (
            sum(abs(x) for x in prior_value if x < 0)
            * costs.borrow_bps
            / 10_000
            / costs.sessions
        )
        cash -= borrow
        marked = shares * prices.iloc[t].to_numpy()
        before = cash + marked.sum()
        fee = 0.0
        if t == start or (
            spec.kind != "buy_hold" and (t - start) % spec.rebalance == 0
        ):
            w = target_weights(prices.iloc[:t], spec).to_numpy()
            rate = costs.trade_bps / 10_000
            after = brentq(
                lambda equity: equity + rate * sum(abs(equity * w - marked)) - before,
                0,
                before,
            )
            fee = rate * sum(abs(after * w - marked))
            new_shares = after * w / prices.iloc[t].to_numpy()
            cash -= ((new_shares - shares) * prices.iloc[t].to_numpy()).sum() + fee
            shares = new_shares
        records.append(
            [cash + sum(shares * prices.iloc[t].to_numpy()), cash, fee, borrow]
        )
    return np.array(records)


@pytest.mark.parametrize("spec", strategies(), ids=lambda s: s.kind)
def test_every_fixed_strategy_against_independent_share_ledger(spec):
    p = synthetic_prices().iloc[:390]
    costs = Costs(17, 340)
    expected = share_reference(p, spec, costs, 274, len(p))
    actual = backtest(p, spec, costs, start=274)
    np.testing.assert_allclose(
        actual.daily[["equity", "cash", "trade_cost", "borrow_cost"]],
        expected,
        atol=2e-8,
        rtol=2e-11,
    )


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    st.lists(
        st.tuples(
            st.floats(-0.15, 0.15, allow_nan=False, allow_infinity=False),
            st.floats(-0.15, 0.15, allow_nan=False, allow_infinity=False),
        ),
        min_size=12,
        max_size=35,
    ),
    st.floats(0, 100, allow_nan=False, allow_infinity=False),
)
def test_random_self_financing_and_price_scale_invariance(changes, fee):
    p = pd.DataFrame(
        100 * np.cumprod(1 + np.array(changes), axis=0),
        index=pd.bdate_range("2020-01-01", periods=len(changes)),
        columns=["A", "B"],
    )
    spec = Strategy("momentum", lookback=3, skip=0, holdings=1, rebalance=2)
    costs = Costs(fee, 250)
    result = backtest(p, spec, costs)
    reference = share_reference(p, spec, costs, 4, len(p))
    np.testing.assert_allclose(
        result.daily[["equity", "cash", "trade_cost", "borrow_cost"]],
        reference,
        atol=1e-8,
    )
    scaled = backtest(p * np.array([1 / 1024, 1024]), spec, costs)
    np.testing.assert_allclose(result.daily, scaled.daily, atol=1e-8)
    # Reconstruct marked P&L independently from preceding portfolio exposures.
    previous_equity = result.initial_equity
    previous_values = np.zeros(2)
    for t, (day, row) in enumerate(result.daily.iterrows(), start=4):
        marked = previous_values * (p.iloc[t] / p.iloc[t - 1]).to_numpy()
        pnl = sum(marked - previous_values)
        assert row.equity == pytest.approx(
            previous_equity + pnl - row.trade_cost - row.borrow_cost, abs=1e-8
        )
        assert row.equity == pytest.approx(
            row.cash + row.equity * result.weights.loc[day].sum(), abs=1e-8
        )
        previous_equity = row.equity
        previous_values = row.equity * result.weights.loc[day].to_numpy()


def test_optimisers_against_analytic_diagonal_and_scipy():
    # Orthogonal, zero-mean observations give an exactly diagonal sample covariance.
    a = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    r = pd.DataFrame(a * np.array([0.01, 0.02, 0.04]), columns=list("ABC"))
    cov = shrunk_covariance(r)
    inverse_variance = 1 / np.diag(cov)
    inverse_variance /= inverse_variance.sum()
    inverse_volatility = 1 / np.sqrt(np.diag(cov))
    inverse_volatility /= inverse_volatility.sum()
    np.testing.assert_allclose(minimum_variance(r), inverse_variance, atol=1e-8)
    np.testing.assert_allclose(
        equal_risk_contribution(r), inverse_volatility, atol=1e-8
    )
    rng = np.random.default_rng(47)
    x = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5))
    r = pd.DataFrame(x)
    cov = shrunk_covariance(r)
    cov /= np.linalg.norm(cov, 2)
    oracle = minimize(
        lambda w: w @ cov @ w,
        np.ones(5) / 5,
        jac=lambda w: 2 * cov @ w,
        bounds=[(0, 1)] * 5,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones(5),
        },
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 2000},
    )
    assert oracle.success
    w = minimum_variance(r).to_numpy()
    exact = np.linalg.solve(cov, np.ones(5))
    exact /= exact.sum()
    assert exact.min() > 0  # This fixture has an interior analytic solution.
    np.testing.assert_allclose(w, exact, atol=1e-8)
    assert abs(w @ cov @ w - oracle.fun) < 1e-12
    gradient = cov @ w
    np.testing.assert_allclose(
        gradient[w > 1e-7], np.full(sum(w > 1e-7), w @ cov @ w), atol=2e-8
    )
    assert (gradient[w <= 1e-7] >= w @ cov @ w - 2e-8).all()


@pytest.mark.parametrize("lags", [0, 1, 5, 12])
def test_factor_hac_matches_statsmodels_with_serial_dependence(lags):
    rng = np.random.default_rng(35)
    f = pd.DataFrame(
        rng.normal(0, 0.01, (400, 4)), columns=["Mkt-RF", "SMB", "HML", "RF"]
    )
    error = rng.normal(0, 0.002, 400)
    for t in range(1, len(error)):
        error[t] += 0.65 * error[t - 1]
    y = 0.0002 + f.iloc[:, :3] @ np.array([1.2, -0.4, 0.7]) + f.RF + error
    expected = sm.OLS(y - f.RF, sm.add_constant(f.iloc[:, :3])).fit()
    covariance = cov_hac(expected, nlags=lags, use_correction=True)
    actual = factor_regression(y, f, lags=lags)
    assert actual["annual_alpha"] == pytest.approx(
        expected.params.iloc[0] * 252, abs=1e-11
    )
    assert actual["annual_alpha_se_hac"] == pytest.approx(
        np.sqrt(covariance[0, 0]) * 252, rel=1e-10
    )
    assert actual["alpha_t_hac"] == pytest.approx(
        expected.params.iloc[0] / np.sqrt(covariance[0, 0]), rel=1e-10
    )
    assert actual["r_squared"] == pytest.approx(expected.rsquared)


def test_metrics_hand_calculated_initial_fee_and_drawdown():
    p = pd.DataFrame(
        [100, 100, 120, 90],
        index=pd.bdate_range("2020-01-01", periods=4),
        columns=["A"],
    )
    result = backtest(p, Strategy("buy_hold"), Costs(100, 0), initial_equity=101)
    m = metrics(result, sessions=3)
    r = np.array([100 / 101 - 1, 0.2, -0.25])
    assert m["total_return"] == pytest.approx(90 / 101 - 1)
    assert m["cagr"] == pytest.approx(90 / 101 - 1)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["annual_volatility"] == pytest.approx(np.std(r, ddof=1) * np.sqrt(3))
    assert m["sharpe"] == pytest.approx(np.mean(r) * np.sqrt(3) / np.std(r, ddof=1))


def test_lifecycle_reference_short_dividend_split_halt_and_settlement():
    # Total-return marks: raw 100 -> 50 after a 2:1 split gives no gain/loss.
    # Raw ex-dividend 49 + $1 dividend also gives no gain/loss. Do not add it twice.
    dates = pd.bdate_range("2024-01-01", periods=6)
    state = pd.DataFrame(
        ["active", "active", "active", "halted", "delisted", "retired"],
        index=dates,
        columns=["A"],
    )
    active = state == "active"
    prices = pd.DataFrame(
        [100, 100, 100, np.nan, np.nan, np.nan], index=dates, columns=["A"]
    )
    payoff = prices * 0 + np.nan
    payoff.iloc[4, 0] = -0.4
    tape = MarketTape(
        prices,
        pd.DataFrame(1e8, index=dates, columns=["A"]).where(active),
        state,
        state.isin(["active", "halted"]),
        active,
        payoff,
    )
    ex = Execution(
        0, 0, 252, participation=1, adv_window=1, min_adv_sessions=1, min_adv=0
    )

    def short(history, date, spec):
        return pd.Series(-0.5, index=history.columns)

    r = simulate(tape, Strategy("buy_hold"), ex, signal=short, initial_equity=100)
    # Initial short is -50, cash 150. Three nights at .0001*50; payoff buys back at 30.
    assert r.daily.equity.tolist() == pytest.approx(
        [100, 99.995, 99.99, 119.985, 119.985]
    )
    assert r.daily.cash.iloc[-1] == pytest.approx(119.985)
    assert r.daily.stale_gross.iloc[2] > 0
    assert r.trades.iloc[1:].abs().sum().sum() == 0
