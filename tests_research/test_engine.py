"""Accounting, temporal causality and strategy contract regression tests."""

import numpy as np
import pandas as pd
import pytest

from trade_hub.research.__main__ import (
    read_long_prices,
    read_prices,
    run_suite,
    strategies,
    synthetic_prices,
)
from trade_hub.research.engine import (
    Costs,
    Strategy,
    backtest,
    metrics,
    target_weights,
    validate_prices,
)


def panel(values: list[list[float]]) -> pd.DataFrame:
    return pd.DataFrame(
        values,
        index=pd.bdate_range("2020-01-01", periods=len(values)),
        columns=[chr(65 + i) for i in range(len(values[0]))],
    )


@pytest.mark.parametrize("spec", strategies(), ids=lambda s: s.kind)
def test_future_shocks_do_not_change_past(spec: Strategy) -> None:
    p = synthetic_prices()
    altered = p.copy()
    altered.iloc[500:] *= 1.08
    a = backtest(p, spec, start=274)
    b = backtest(altered, spec, start=274)
    pd.testing.assert_frame_equal(
        a.daily.loc[: p.index[499]], b.daily.loc[: p.index[499]]
    )
    pd.testing.assert_frame_equal(
        a.weights.loc[: p.index[499]], b.weights.loc[: p.index[499]]
    )
    assert np.isfinite(a.daily.to_numpy()).all()


def test_next_close_execution_and_no_same_bar_return() -> None:
    p = panel([[100], [200], [400], [800]])
    result = backtest(p, Strategy("buy_hold"), Costs(0, 0), initial_equity=100)
    assert result.daily.equity.tolist() == pytest.approx([100, 200, 400])
    assert result.daily["return"].tolist() == pytest.approx([0, 1, 1])


def test_exact_self_financing_cost_and_initial_drawdown() -> None:
    p = panel([[100], [100], [100]])
    result = backtest(p, Strategy("buy_hold"), Costs(100, 0), initial_equity=100)
    assert result.daily.equity.iloc[0] == pytest.approx(100 / 1.01)
    assert result.daily.cash.iloc[0] == pytest.approx(0)
    assert metrics(result)["max_drawdown"] == pytest.approx(1 / 1.01 - 1)
    assert result.daily.trade_cost.sum() == pytest.approx(100 - 100 / 1.01)


def test_weight_drift_without_rebalance() -> None:
    p = panel([[100, 100], [100, 100], [200, 100], [200, 100]])
    result = backtest(p, Strategy("buy_hold"), Costs(0, 0), initial_equity=100)
    assert result.weights.iloc[1].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert result.trades.iloc[1:].abs().sum().sum() == 0
    assert result.daily.equity.iloc[-1] == pytest.approx(150)


def test_short_borrow_and_neutrality() -> None:
    p = panel([[100, 100], [110, 90], [120, 80], [120, 80], [120, 80]])
    spec = Strategy("fip_combined", lookback=2, skip=0, holdings=1, rebalance=1)
    result = backtest(p, spec, Costs(0, 2520), initial_equity=100)
    assert result.weights.iloc[0].tolist() == pytest.approx([0.5, -0.5])
    assert result.daily.borrow_cost.iloc[1] == pytest.approx(0.05)
    assert result.daily.net.iloc[0] == pytest.approx(0)


def test_fip_zero_days_are_neutral_and_sleeves_disjoint() -> None:
    p = panel([[100, 100, 100], [110, 90, 100], [110, 90, 100], [120, 80, 100]])
    spec = Strategy("fip_combined", lookback=3, skip=0, holdings=2)
    w = target_weights(p, spec)
    assert w.tolist() == pytest.approx([0.5, -0.5, 0])


@pytest.mark.parametrize(
    "spec", [Strategy("momentum", 2, 0), Strategy("mean_reversion", 2, 0)]
)
def test_flat_panel_does_not_open_arbitrary_rank_positions(spec: Strategy) -> None:
    assert target_weights(panel([[100, 100]] * 3), spec).abs().sum() == 0


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_prices_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        validate_prices(panel([[100], [bad]]))


def test_invalid_calendar_and_duplicate_symbols() -> None:
    p = panel([[1, 2], [2, 3]])
    with pytest.raises(ValueError):
        validate_prices(p.iloc[::-1])
    p.columns = ["A", "A"]
    with pytest.raises(ValueError):
        validate_prices(p)


def test_csv_and_suite(tmp_path) -> None:
    p = synthetic_prices()
    csv_path = tmp_path / "prices.csv"
    p.to_csv(csv_path, index_label="date")
    restored, digest = read_prices(csv_path)
    assert len(digest) == 64
    np.testing.assert_allclose(restored.to_numpy(), p.to_numpy())
    output = tmp_path / "results"
    rows = run_suite(
        restored, output, {"kind": "synthetic", "empirical": False}, (5.0,)
    )
    assert len(rows) == 28
    assert (output / "manifest.json").is_file()
    assert len(list(output.glob("*/cost_*/*/daily.csv"))) == 28
    with pytest.raises(FileExistsError):
        run_suite(restored, output, {"kind": "synthetic"}, (5.0,))


def test_insolvency_is_not_hidden() -> None:
    p = panel([[100], [90], [80], [80], [240]])
    spec = Strategy("fip_short", lookback=2, skip=0, holdings=1)
    with pytest.raises(ValueError, match="insolvent"):
        backtest(p, spec, Costs(0, 0), initial_equity=100)


def test_long_price_import_rejects_missing_and_duplicate_bars(tmp_path) -> None:
    csv_path = tmp_path / "long.csv"
    csv_path.write_text(
        "date,symbol,adjusted_close\n2020-01-01,A,100\n2020-01-01,B,90\n2020-01-02,A,101\n2020-01-02,B,92\n"
    )
    prices, digest = read_long_prices(csv_path)
    assert prices.shape == (2, 2)
    assert len(digest) == 64
    original = csv_path.read_text()
    csv_path.write_text(original + "2020-01-02,B,93\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_long_prices(csv_path)
    csv_path.write_text(original.rsplit("2020-01-02,B,92", 1)[0])
    with pytest.raises(ValueError, match="missing bars"):
        read_long_prices(csv_path)
