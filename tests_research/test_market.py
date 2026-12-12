"""Dynamic lifecycle, causality, capacity and filing tests with hand-checkable fixtures."""

from dataclasses import replace
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from trade_hub.research.engine import Costs, Strategy, backtest
from trade_hub.research.fundamentals import (
    Filing,
    FilingBook,
    accrual_scores,
    accrual_signal,
)
from trade_hub.research.market import Execution, MarketTape, simulate


def tape(values, states=None, members=None, locates=None, payoffs=None, volume=1e7):
    prices = pd.DataFrame(
        values,
        index=pd.bdate_range("2024-01-01", periods=len(values)),
        columns=[f"ID{i}" for i in range(len(values[0]))],
        dtype=float,
    )

    def frame(v):
        return pd.DataFrame(v, index=prices.index, columns=prices.columns)

    state = (
        frame(states) if states is not None else frame(np.full(prices.shape, "active"))
    )
    active = state == "active"
    return MarketTape(
        prices,
        frame(np.full(prices.shape, volume)).where(active),
        state,
        frame(members) if members is not None else state.isin(["active", "halted"]),
        frame(locates) if locates is not None else active,
        frame(payoffs) if payoffs is not None else frame(np.full(prices.shape, np.nan)),
    )


FREE = Execution(0, 0, 0, participation=1, adv_window=1, min_adv_sessions=1, min_adv=0)


def test_independent_complete_panel_engine_equivalence():
    t = tape([[100, 100], [100, 100], [120, 80], [130, 70]])
    spec = Strategy("buy_hold")
    a = backtest(t.close, spec, Costs(0, 0), initial_equity=100)
    b = simulate(t, spec, FREE, initial_equity=100)
    np.testing.assert_allclose(a.daily.equity, b.daily.equity)
    np.testing.assert_allclose(a.weights, b.weights)


def test_delisting_total_loss_and_halt_no_fabricated_trade():
    t = tape(
        [[100], [100], [None], [None], [None]],
        states=[["active"], ["active"], ["halted"], ["delisted"], ["retired"]],
        payoffs=[[None], [None], [None], [-0.75], [None]],
    )
    result = simulate(t, Strategy("buy_hold"), FREE, initial_equity=100)
    assert result.daily.equity.tolist() == pytest.approx([100, 100, 25, 25])
    assert result.daily.stale_gross.iloc[1] == 1
    assert result.trades.iloc[1:].abs().sum().sum() == 0
    assert result.daily.cash.iloc[-1] == 25


def test_ipo_cannot_be_selected_before_enough_history():
    t = tape(
        [[100, None], [101, None], [102, 100], [103, 200], [104, 400], [105, 800]],
        states=[
            ["active", "not_listed"],
            ["active", "not_listed"],
            *[["active", "active"]] * 4,
        ],
    )
    spec = Strategy("momentum_long", lookback=2, skip=0, holdings=1, rebalance=1)
    r = simulate(t, spec, FREE, initial_equity=100)
    assert r.weights.ID1.iloc[0] == 0
    assert r.weights.ID1.iloc[1] == 0
    assert r.weights.ID1.iloc[2] > 0


def test_execution_capacity_uses_previous_volume_not_future():
    t = tape([[100], [100], [100], [100]], volume=1000)
    ex = replace(FREE, participation=0.01)
    changed = t.dollar_volume.copy()
    changed.iloc[1] = 1000000
    a = simulate(t, Strategy("buy_hold"), ex, initial_equity=100)
    b = simulate(
        replace(t, dollar_volume=changed), Strategy("buy_hold"), ex, initial_equity=100
    )
    assert a.trades.iloc[0, 0] == b.trades.iloc[0, 0] == 10
    assert a.daily.unfilled_notional.iloc[0] == 90


def test_borrow_unavailable_no_new_shorts_and_recall_exit():
    t = tape(
        [[100, 100], [110, 90], [120, 80], [120, 80], [120, 80], [120, 80]],
        locates=[[True, True]] * 4 + [[True, False]] * 2,
    )
    spec = Strategy("momentum", 2, 0, 1, 1)
    result = simulate(t, spec, FREE, initial_equity=100)
    assert result.weights.ID1.iloc[0] < 0
    assert result.weights.ID1.iloc[1] == 0
    assert result.weights.ID1.iloc[2] == 0


def test_membership_exit_not_future_membership_selection():
    t = tape([[100, 100]] * 5, members=[[True, True]] * 3 + [[True, False]] * 2)
    r = simulate(t, Strategy("buy_hold"), FREE, initial_equity=100)
    assert r.weights.ID1.iloc[0] == 0.5
    assert r.weights.ID1.iloc[1] == 0.5
    assert r.weights.ID1.iloc[2] == 0


def test_future_price_and_membership_changes_do_not_change_earlier_orders():
    t = tape(
        [[100, 100], [100, 100], [110, 90], [120, 80], [130, 70], [140, 60], [150, 50]]
    )
    spec = Strategy("momentum", 2, 0, 1, 1)
    a = simulate(t, spec, FREE)
    p = t.close.copy()
    p.iloc[5:] *= 2
    m = t.member.copy()
    m.iloc[5:, 0] = False
    b = simulate(replace(t, close=p, member=m), spec, FREE)
    pd.testing.assert_frame_equal(a.trades.iloc[:2], b.trades.iloc[:2])
    pd.testing.assert_frame_equal(a.daily.iloc[:2], b.daily.iloc[:2])


def test_cost_and_gross_budget():
    t = tape([[100, 100]] * 5)
    ex = replace(FREE, trade_bps=10, impact_bps=50, participation=0.1)
    r = simulate(t, Strategy("buy_hold"), ex, initial_equity=100)
    assert r.daily.trade_cost.iloc[0] > 0
    assert r.daily.gross.iloc[0] <= 1 + 1e-12
    assert r.daily.cash.iloc[0] >= -1e-10
    assert r.daily.equity.iloc[0] == pytest.approx(100 - r.daily.trade_cost.iloc[0])


@pytest.mark.parametrize(
    "bad", ["zero", "missing", "revival", "terminal_without_payoff"]
)
def test_reject_corrupt_tape(bad):
    if bad == "zero":
        t = tape([[100], [0]])
    elif bad == "missing":
        t = tape([[100], [None]])
    elif bad == "revival":
        t = tape(
            [[100], [None], [100]],
            states=[["active"], ["delisted"], ["active"]],
            payoffs=[[None], [-1], [None]],
        )
    else:
        t = tape([[100], [None]], states=[["active"], ["delisted"]])
    with pytest.raises(ValueError):
        t.validate()


def filing(id, year, available, current_assets=60):
    return Filing(
        id, date(year, 12, 31), available, 100, 50, current_assets, 30, 10, 5, 2, 20, 3
    )


def dt(y, m, d):
    return datetime(y, m, d, tzinfo=UTC)


def test_filing_restatement_cutoff_and_accrual_formula():
    old = filing("ID0", 2022, dt(2023, 2, 1), 50)
    first = filing("ID0", 2023, dt(2024, 2, 1), 60)
    revised = filing("ID0", 2023, dt(2024, 5, 1), 90)
    book = FilingBook([revised, first, old])
    assert book.as_of("ID0", dt(2024, 1, 1)) == (old,)
    assert book.as_of("ID0", dt(2024, 3, 1)) == (first, old)
    assert book.as_of("ID0", dt(2024, 5, 1)) == (revised, old)
    assert accrual_scores(first, old) == pytest.approx((0.07, 0.60))


def test_fundamental_signal_causal_and_integration():
    old_a = filing("ID0", 2022, dt(2023, 2, 1), 50)
    old_b = filing("ID1", 2022, dt(2023, 2, 1), 50)
    new_a = filing("ID0", 2023, dt(2024, 1, 2), 50)
    new_b = filing("ID1", 2023, dt(2024, 1, 2), 80)
    revised = filing("ID0", 2023, dt(2024, 1, 5), 95)
    book = FilingBook([old_a, old_b, new_a, new_b, revised])
    t = tape([[100, 100]] * 8)
    spec = Strategy("momentum", 2, 0, 1, 1)
    r = simulate(
        t,
        spec,
        FREE,
        signal=accrual_signal(book, "sta"),
        history_required=1,
        initial_equity=100,
    )
    assert r.weights.iloc[0].abs().sum() == 0
    assert r.weights.ID0.iloc[1] > 0 and r.weights.ID1.iloc[1] < 0
    assert r.weights.ID0.iloc[4] < 0 and r.weights.ID1.iloc[4] > 0


def test_explicit_calendar_and_state_import(tmp_path):
    from trade_hub.research.lifecycle import read_tape

    t = tmp_path / "tape.csv"
    cal = tmp_path / "calendar.csv"
    cal.write_text("date\n2024-01-01\n2024-01-02\n")
    t.write_text(
        "date,security_id,state,adjusted_close,dollar_volume,member,borrow,delist_return\n"
        "2024-01-01,A,active,100,100000,true,true,\n2024-01-02,A,delisted,,,false,false,-1\n"
    )
    market = read_tape(t, cal)
    assert market.close.shape == (2, 1)
    assert market.delist_return.iloc[1, 0] == -1
    cal.write_text("date\n2024-01-01\n2024-01-02\n2024-01-03\n")
    with pytest.raises(ValueError, match="calendar"):
        read_tape(t, cal)


def test_synthetic_lifecycle_has_all_explicit_events():
    from trade_hub.research.lifecycle import synthetic_market

    market, book = synthetic_market()
    market.validate()
    assert set(market.state.to_numpy().ravel()) == {
        "not_listed",
        "active",
        "halted",
        "delisted",
        "retired",
    }
    assert len(book.as_of("S00", dt(2020, 7, 1))) > 1
