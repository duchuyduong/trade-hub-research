"""Independent numerical, temporal and local integration checks; no external calls."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from trade_hub.data.reconstructed import WEALTH_QUERY, reconstruct_dataset
from trade_hub.data.recovery_audit import local_connection, session_calendar
from trade_hub.research.__main__ import strategies, synthetic_prices
from trade_hub.research.engine import Costs, backtest
from trade_hub.research.equity.accounting import (
    piecewise_equity,
    share_ledger,
    stock_metrics,
    verify_account,
)
from trade_hub.research.equity.dataset import (
    DataBlocked,
    build_panel,
    freeze_cohort,
    observed_cohort_tape,
)
from trade_hub.research.equity.references import compare_track, parse_yahoo
from trade_hub.research.provenance import package_source_hash


def test_exceptional_calendar_closures_and_non_session_bounds():
    cal = pd.DatetimeIndex(session_calendar("2001-09-01", "2001-09-30").date)
    assert pd.Timestamp("2001-09-10") in cal
    assert pd.Timestamp("2001-09-17") in cal
    assert not cal.isin(pd.date_range("2001-09-11", "2001-09-14")).any()
    assert len(session_calendar("2004-01-01", "2004-12-31")) == 252


def test_package_hash_covers_nested_modules_and_paths(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "top.py").write_text("x=1")
    nested = tmp_path / "data" / "actions.py"
    nested.write_text("x=2")
    first = package_source_hash(tmp_path)
    nested.write_text("x=3")
    second = package_source_hash(tmp_path)
    nested.rename(nested.with_name("renamed.py"))
    assert len({first, second, package_source_hash(tmp_path)}) == 3


def test_out_of_core_wealth_independent_exact_reference_and_gap(tmp_path):
    connection = local_connection(tmp_path)
    try:
        dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-07"])
        raw = pd.DataFrame(
            {
                "symbol": ["A"] * 3,
                "fiscal_date_ending": dates,
                "close": [Decimal(100), Decimal(49), Decimal(90)],
                "dividend_amount": [Decimal(0), Decimal(1), Decimal(0)],
                "split_coefficient": [Decimal(1), Decimal(2), Decimal(1)],
            }
        )
        calendar = session_calendar("2020-01-02", "2020-01-07")
        connection.register("bars", raw)
        connection.register("calendar", calendar)
        result = (
            connection.sql(WEALTH_QUERY).fetchdf().sort_values("fiscal_date_ending")
        )
        assert result.total_return_index.tolist() == [100, 100, 100]
        assert result.split_index.iloc[1] == pytest.approx(98)
        assert result.segment.tolist() == [1, 1, 2]
        assert np.isnan(result.total_gross_return.iloc[2])
        raw.to_parquet(tmp_path / "canonical-daily.parquet")
        calendar.to_parquet(tmp_path / "calendar.parquet")
        (tmp_path / "manifest.json").write_text('{"status":"complete"}')
        reconstruct_dataset(tmp_path, tmp_path / "derived")
        assert (
            json.loads((tmp_path / "derived" / "summary.json").read_text())["rows"] == 3
        )
    finally:
        connection.close()


@settings(max_examples=50, deadline=None, derandomize=True)
@given(
    st.lists(
        st.tuples(
            st.floats(-10000, 10000, allow_nan=False, allow_infinity=False),
            st.floats(-1, 1, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=12,
    ),
    st.floats(0, 0.01, allow_nan=False, allow_infinity=False),
)
def test_analytic_fee_root_against_external_brent_solver(pairs, rate):
    array = np.array(pairs)
    marked = array[:, 0]
    weights = array[:, 1] / max(1, np.abs(array[:, 1]).sum())
    initial = 100000.0
    expected = brentq(
        lambda e: e + rate * np.abs(e * weights - marked).sum() - initial, 0, initial
    )
    assert piecewise_equity(initial, marked, weights, rate) == pytest.approx(
        expected, abs=1e-7
    )


@pytest.mark.parametrize("spec", strategies(), ids=lambda s: s.kind)
def test_stock_share_ledger_all_strategies_and_expanded_metrics(spec):
    prices = synthetic_prices().iloc[:310]
    costs = Costs(23, 290)
    result = backtest(prices, spec, costs, start=274)
    expected = share_ledger(prices, spec, costs, 274, len(prices))
    checks = verify_account(result, expected)
    assert checks["max_absolute_equity_error"] < 1e-7
    risk_free = pd.Series(0.0001, index=result.daily.index)
    measured = stock_metrics(result, risk_free)
    r = result.daily["return"].to_numpy()
    rms = np.sqrt(sum(min(x, 0) ** 2 for x in r) / len(r))
    if rms:
        assert measured["sortino_zero_mar"] == pytest.approx(
            r.mean() * np.sqrt(252) / rms
        )
    assert measured["annual_turnover"] == pytest.approx(
        result.daily.turnover.sum() * 252 / len(r)
    )
    with pytest.raises(ValueError, match="aligned"):
        stock_metrics(result, risk_free.iloc[1:])


def calibration_fixture(path: Path) -> None:
    dates = pd.DatetimeIndex(session_calendar("2004-01-01", "2004-12-31").date)
    bars = pd.DataFrame(
        [
            (symbol, date, 10, 10, 1, 1, volume)
            for symbol, volume in (("A", 100), ("B", 200), ("C", 50))
            for date in dates
        ],
        columns=[
            "symbol",
            "fiscal_date_ending",
            "open",
            "close",
            "split_coefficient",
            "dividend_amount",
            "volume",
        ],
    )
    bars.to_parquet(path / "canonical-daily.parquet")
    (path / "manifest.json").write_text('{"status":"complete"}')
    (path / "audit.json").write_text("{}")


def test_cohort_selection_never_uses_future_availability_or_return(tmp_path):
    calibration_fixture(tmp_path)
    before = freeze_cohort(tmp_path, tmp_path / "cohort", holdings=2)
    raw = pd.read_parquet(tmp_path / "canonical-daily.parquet")
    future = raw.iloc[:1].copy()
    future["symbol"] = "C"
    future["fiscal_date_ending"] = pd.Timestamp("2024-10-25")
    future["close"] = 1000000
    pd.concat([raw, future]).to_parquet(
        tmp_path / "canonical-daily.parquet", index=False
    )
    after = freeze_cohort(tmp_path, tmp_path / "cohort2", holdings=2)
    assert before == after == ["B", "A"]
    with pytest.raises(DataBlocked, match="no names removed"):
        build_panel(
            tmp_path,
            tmp_path / "cohort",
            tmp_path / "blocked",
            first="2005-01-03",
            last="2005-01-04",
        )
    assert len(json.loads((tmp_path / "blocked" / "blocked.json").read_text())) == 2
    assert (
        json.loads((tmp_path / "blocked" / "manifest.json").read_text())["status"]
        == "failed"
    )


def test_observed_tape_never_assumes_borrow_or_missing_states():
    prices = synthetic_prices().iloc[:20]
    volume = prices * 100000
    tape = observed_cohort_tape(prices, volume)
    assert not tape.borrow.any().any()
    assert (
        observed_cohort_tape(prices, volume, hypothetical_borrow=True)
        .borrow.all()
        .all()
    )
    states = tape.state.copy()
    states.iloc[3, 0] = None
    with pytest.raises(ValueError):
        observed_cohort_tape(prices, volume, states=states)
    volume.iloc[3, 0] = np.nan
    with pytest.raises(DataBlocked):
        observed_cohort_tape(prices, volume)


def test_reference_closed_date_split_and_forward_dividend_convention(tmp_path):
    def timestamp(date):
        return int(pd.Timestamp(date, tz="America/New_York").timestamp())

    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps(
            {
                "chart": {
                    "error": None,
                    "result": [
                        {
                            "meta": {"symbol": "A"},
                            "timestamp": [
                                timestamp("2001-09-10"),
                                timestamp("2001-09-17"),
                            ],
                            "indicators": {
                                "quote": [{"close": [50, 49]}],
                                "adjclose": [{"adjclose": [48, 49]}],
                            },
                            "events": {
                                "splits": {
                                    "event": {
                                        "date": timestamp("2001-09-12"),
                                        "numerator": 2,
                                        "denominator": 1,
                                    }
                                },
                                "dividends": {
                                    "event": {
                                        "date": timestamp("2001-09-17"),
                                        "amount": 1,
                                    }
                                },
                            },
                        }
                    ],
                }
            }
        )
    )
    reference = parse_yahoo(path, "A")
    assert reference.reference_split.tolist() == [1, 2]
    assert reference.reference_split_mapped_from_closed_date.tolist() == [False, True]
    raw = pd.DataFrame(
        {
            "symbol": ["A"] * 2,
            "fiscal_date_ending": reference.index,
            "close": [100, 49],
            "dividend_amount": [0, 1],
            "split_coefficient": [1, 2],
        }
    )
    _, report = compare_track(raw, reference, reference.index)
    assert report["max_absolute_forward_error"] == 0
    assert report["max_adjusted_close_convention_difference"] > 0
    with pytest.raises(ValueError, match="identity"):
        parse_yahoo(path, "WRONG")


def test_historical_study_local_end_to_end_accounting_and_inference(
    tmp_path, monkeypatch
):
    import trade_hub.research.equity.study as study

    prices = synthetic_prices().iloc[:500]
    prices.to_parquet(tmp_path / "total_return_panel.parquet")
    (prices * 100000).to_parquet(tmp_path / "raw_dollar_volume.parquet")
    rng = np.random.default_rng(88)
    factors = pd.DataFrame(
        rng.normal(0, 0.001, (len(prices), 4)),
        index=prices.index,
        columns=["Mkt-RF", "SMB", "HML", "RF"],
    )
    archive = tmp_path / "factors.zip"
    archive.write_bytes(b"local fixture; never a live download")
    protocol = tmp_path / "protocol.md"
    protocol.write_text("fixture, not empirical evidence")
    monkeypatch.setattr(study, "parse_factors", lambda *args: factors)
    periods = tuple(
        (name, str(prices.index[a].date()), str(prices.index[b].date()))
        for name, a, b in (
            ("development", 274, 370),
            ("holdout", 371, 499),
            ("full", 274, 499),
        )
    )
    from quality_fixtures import comparison_fixture

    from trade_hub.research.equity.acceptance import assess

    comparisons = comparison_fixture(tmp_path, prices, prices * 100000)
    assess(
        tmp_path,
        comparisons,
        tmp_path / "quality",
        study_role="vendor_sensitivity_source",
        protocol=protocol,
    )
    acceptance = tmp_path / "quality" / "acceptance.json"
    monkeypatch.setattr(study, "SENSITIVITY_PERIODS", periods)
    study.run_study(
        tmp_path,
        archive,
        tmp_path / "study",
        protocol,
        acceptance,
        periods=periods,
        lifecycle=True,
        rolling=False,
        draws=100,
    )
    output = tmp_path / "study"
    summary = pd.read_csv(output / "summary.csv")
    assert len(summary) == 126
    assert len(pd.read_csv(output / "lifecycle-summary.csv")) == 126
    assert len(pd.read_csv(output / "factor-attribution.csv")) == 378
    inference = pd.read_csv(output / "primary-inference.csv")
    assert (
        len(inference) == 12
        and inference.p_holm_global_primary_family.ge(inference.p_positive).all()
    )
    assert len(pd.read_csv(output / "independent-checks.csv")) == 126
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-cache"))
    from trade_hub.research.equity.figures import render

    render(output, tmp_path / "presentation")
    assert len(list((tmp_path / "presentation").glob("*.png"))) == 4
    assert "momentum_short" in (tmp_path / "presentation" / "report.md").read_text()


def test_presentation_figures_from_complete_fixture(tmp_path):
    from trade_hub.research.equity.figures import render

    with pytest.raises(FileNotFoundError):
        render(tmp_path, tmp_path / "figures")


def test_execution_never_fills_zero_volume_and_caps_realised_participation():
    from trade_hub.research.engine import Strategy
    from trade_hub.research.market import Execution, simulate

    dates = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"A": [100.0] * 4}, index=dates)
    volume = pd.DataFrame({"A": [1e6, 0, 100.0, 1e6]}, index=dates)
    tape = observed_cohort_tape(prices, volume)
    result = simulate(
        tape,
        Strategy("trend", lookback=2, skip=0, rebalance=1),
        Execution(
            trade_bps=0,
            impact_bps=0,
            adv_window=1,
            min_adv_sessions=1,
            min_adv=0,
            participation=0.02,
        ),
        start=1,
        history_required=1,
        signal=lambda history, date, spec: pd.Series(1.0, index=history.columns),
    )
    assert result.trades.A.iloc[0] == 0
    assert result.trades.A.iloc[1] == 0  # lagged ADV itself is zero
    assert result.trades.A.iloc[2] <= 2  # prior tiny volume bounds the next fill
    assert result.daily.unfilled_notional.iloc[0] > 0


def test_reference_basket_complete_panel_and_independent_validation(tmp_path):
    from trade_hub.research.equity.dataset import build_reference_baskets
    from trade_hub.research.equity.references import (
        REFERENCE_SYMBOLS,
        validate_references,
    )

    audit = tmp_path / "audit"
    refs = tmp_path / "references"
    snapshot = tmp_path / "snapshot"
    audit.mkdir()
    refs.mkdir()
    (snapshot / "DailyAdjustedData").mkdir(parents=True)
    dates = pd.DatetimeIndex(session_calendar("2010-07-01", "2024-10-25").date)
    frames = []
    for symbol in REFERENCE_SYMBOLS:
        n = len(dates)
        close = np.r_[np.full(20, 100.0), np.full(n - 20, 50.0)]
        split = np.ones(n)
        split[20] = 2
        dividends = np.zeros(n)
        dividends[30] = 1
        frames.append(
            pd.DataFrame(
                {
                    "DailyAdjustedID": np.arange(n) + len(frames) * n,
                    "symbol": symbol,
                    "fiscal_date_ending": dates,
                    "close": close,
                    "open": close,
                    "high": close,
                    "low": close,
                    "volume": np.full(n, 100.0),
                    "dividend_amount": dividends,
                    "split_coefficient": split,
                }
            )
        )
        timestamps = dates.tz_localize("America/New_York").as_unit("s").asi8.tolist()
        response = {
            "chart": {
                "error": None,
                "result": [
                    {
                        "meta": {"symbol": symbol},
                        "timestamp": timestamps,
                        "indicators": {
                            "quote": [{"close": [50.0] * n}],
                            "adjclose": [{"adjclose": [50.0] * n}],
                        },
                        "events": {
                            "dividends": {"one": {"date": timestamps[30], "amount": 1}},
                            "splits": {
                                "one": {
                                    "date": timestamps[20],
                                    "numerator": 2,
                                    "denominator": 1,
                                }
                            },
                        },
                    }
                ],
            }
        }
        (refs / f"{symbol}.json").write_text(json.dumps(response))
    raw = pd.concat(frames, ignore_index=True)
    raw.to_parquet(audit / "canonical-daily.parquet")
    raw.to_parquet(snapshot / "DailyAdjustedData" / "part-00000.parquet")
    (snapshot / "manifest.json").write_text('{"status":"complete"}')
    build_reference_baskets(audit, refs, tmp_path / "basket")
    source = pd.read_parquet(
        tmp_path / "basket" / "source" / "total_return_panel.parquet"
    )
    reference = pd.read_parquet(
        tmp_path / "basket" / "reference" / "total_return_panel.parquet"
    )
    pd.testing.assert_frame_equal(source, reference)
    validate_references(snapshot, refs, tmp_path / "comparison")
    assert all(
        r["max_absolute_forward_error"] == 0
        for r in json.loads((tmp_path / "comparison" / "validation.json").read_text())
    )
    (audit / "manifest.json").write_text('{"status":"complete"}')
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "cohort.json").write_text(
        json.dumps({"symbols": list(REFERENCE_SYMBOLS)})
    )
    assembled, volumes = build_panel(
        audit, cohort, tmp_path / "assembled", first="2010-07-01", last="2024-10-25"
    )
    pd.testing.assert_frame_equal(assembled, source)
    assert not volumes.isna().any().any()


def test_empirical_acceptance_blocks_conflicts_before_any_holdout(tmp_path):
    from trade_hub.data.recovery import digest_file
    from trade_hub.research.equity.acceptance import assess, require_acceptance

    panel = synthetic_prices().iloc[:10, :2]
    panel.to_parquet(tmp_path / "total_return_panel.parquet")
    (panel * 100000).to_parquet(tmp_path / "raw_dollar_volume.parquet")
    comparisons = tmp_path / "comparisons"
    comparisons.mkdir()
    (comparisons / "manifest.json").write_text('{"status":"complete"}')
    from quality_fixtures import comparison_fixture

    comparison_fixture(tmp_path, panel, panel * 100000, output=comparisons)
    reports = [
        {
            "symbol": symbol,
            "status": "compared",
            "missing_reference_sessions": 0,
            "action_ratio_mismatches_above_1bp": i,
        }
        for i, symbol in enumerate(panel.columns)
    ]
    (comparisons / "validation.json").write_text(json.dumps(reports))
    assess(
        tmp_path,
        comparisons,
        tmp_path / "blocked",
        study_role="primary_conditional_cohort",
    )
    assert len(pd.read_csv(tmp_path / "blocked" / "blocked-runs.csv")) == 126
    with pytest.raises(DataBlocked, match="holdout"):
        require_acceptance(tmp_path, tmp_path / "blocked" / "acceptance.json")
    for row in reports:
        row["action_ratio_mismatches_above_1bp"] = 0
    (comparisons / "validation.json").write_text(json.dumps(reports))
    assess(
        tmp_path,
        comparisons,
        tmp_path / "conditional",
        study_role="vendor_sensitivity_source",
    )
    record = require_acceptance(tmp_path, tmp_path / "conditional" / "acceptance.json")
    assert record["panel_sha256"] == digest_file(
        tmp_path / "total_return_panel.parquet"
    )
    panel.iloc[2, 0] = 999
    panel.to_parquet(tmp_path / "total_return_panel.parquet")
    with pytest.raises(DataBlocked):
        require_acceptance(tmp_path, tmp_path / "conditional" / "acceptance.json")


def test_market_benchmark_uses_same_first_close_entry_and_initial_equity():
    from trade_hub.research.equity.figures import benchmark_account

    dates = pd.bdate_range("2020-01-01", periods=3)
    raw = pd.Series([0.50, 0.10, -0.05], index=dates)
    rf = pd.Series(0.0, index=dates)
    account = benchmark_account(raw, rf, invested=True)
    np.testing.assert_allclose(account.daily.equity, [100000, 110000, 104500])
    assert account.daily["return"].iloc[0] == 0
    assert raw.iloc[0] == 0.5  # original factor observations are preserved
    with pytest.raises(ValueError):
        benchmark_account(raw, rf.iloc[1:], invested=True)


def test_reference_rejects_path_traversal_and_open_session_action_omissions(tmp_path):
    from trade_hub.research.equity.references import validate_references

    with pytest.raises(ValueError, match="safe"):
        validate_references(
            tmp_path, tmp_path, tmp_path / "output", symbols=("../escape",)
        )
    dates = (
        pd.to_datetime(["2001-09-17", "2001-09-19"])
        .tz_localize("America/New_York")
        .as_unit("s")
        .asi8.tolist()
    )
    effective = int(pd.Timestamp("2001-09-18", tz="America/New_York").timestamp())
    response = {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {"symbol": "A"},
                    "timestamp": dates,
                    "indicators": {
                        "quote": [{"close": [50, 50]}],
                        "adjclose": [{"adjclose": [50, 50]}],
                    },
                    "events": {
                        "splits": {
                            "one": {"date": effective, "numerator": 2, "denominator": 1}
                        }
                    },
                }
            ],
        }
    }
    path = tmp_path / "A.json"
    path.write_text(json.dumps(response))
    with pytest.raises(ValueError, match="open exchange"):
        parse_yahoo(path, "A")


def test_reconstruction_and_reference_account_reject_invalid_numerics():
    from trade_hub.data.corporate_actions import (
        reconstruct_track,
        share_wealth_reference,
    )

    with pytest.raises(ValueError, match="initial"):
        share_wealth_reference([Decimal(0)], [Decimal(0)], [Decimal(1)])
    dates = pd.bdate_range("2020-01-01", periods=3)
    raw = pd.DataFrame(
        {
            "symbol": ["A"] * 3,
            "fiscal_date_ending": dates,
            "close": [100] * 3,
            "dividend_amount": [0] * 3,
            "split_coefficient": [1] * 3,
        }
    )
    with pytest.raises(ValueError, match="exchange"):
        reconstruct_track(raw, dates[::-1])
    with pytest.raises(ValueError, match="aligned"):
        piecewise_equity(100.0, np.array([20.0]), np.array([2.0]), 0.01)
    with pytest.raises(ValueError, match="insolvent"):
        piecewise_equity(float("nan"), np.array([20.0]), np.array([0.5]), 0.01)
