"""Raw-share accounting and risk invariants on supplied artificial closes."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from trade_hub.research.engine import Costs, Strategy, backtest
from trade_hub.research.market import Execution, MarketTape, simulate
from trade_hub.trading.contracts import Action, Contract, Order, Quote, Session
from trade_hub.trading.engine import Position, Simulator
from trade_hub.trading.risk import Limits


def day(i, p=10, v=100, action=Action(), borrow=True):
    t = datetime(2024, 1, i, tzinfo=UTC)
    return Session(t, {"A": Quote(p, v, t, borrow, action)})


def test_orders_fifo_stop_limit_replacement_and_cancel_races():
    b = Simulator(1000)
    with pytest.raises(ValueError):
        b.submit(Order("x", "A", 1))
    b.advance(day(1))
    o = Order("x", "A", 5, "stop", 11)
    assert b.submit(o).state == "accepted"
    with pytest.raises(ValueError):
        b.submit(o)
    b.submit(Order("y", "A", 3, "limit", 10))
    b.advance(day(2, 11, 20))
    assert b.last["x"].shares == 2 and b.open["y"].quantity == 3
    b.advance(day(3, 10, 40))
    assert b.last["x"].state == "filled" and b.last["y"].shares == 1
    assert b.cancel("x").state == "filled"
    b.replace("y", Order("z", "A", -3))
    with pytest.raises(ValueError):
        b.replace("y", o)
    a = b.advance(day(4, 12))
    assert a.traded == 98
    assert a.fees == pytest.approx(98 * 0.0005)
    assert a.equity == pytest.approx(1000 + 72 - 62 - a.fees)
    assert a.realised == pytest.approx(5)
    assert a.unrealised == pytest.approx(5)
    assert b.last["y"].state == "cancelled"


def test_action_halt_split_and_settlement():
    b = Simulator(1000, commission_bps=0)
    b.advance(day(1))
    b.submit(Order("x", "A", 10))
    b.advance(day(2, 10, 50))
    assert b.advance(day(3, None, 0, borrow=False)).equity == 1000 and b.alert == "halt"
    assert b.submit(Order("bad", "A", 1)).reason == "halt"
    assert b.advance(day(4, 5, action=Action(2, 1))).equity == 1010
    assert b.last["x"].state == "cancelled"
    a = b.advance(day(5, None, 0, Action(settlement=4), False))
    assert (a.equity, a.dividends, a.realised, a.gross) == (1000, 10, -10, 0)
    with pytest.raises(ValueError):
        b.advance(day(6))


@pytest.mark.parametrize(
    "limits,q,reason",
    [
        (Limits(), -1, "borrow"),
        (Limits(order=5), 1, "order"),
        (Limits(outstanding=9), 1, "outstanding"),
        (Limits(), 101, "cash"),
        (Limits(position=0.05), 6, "position"),
        (Limits(gross=0.05), 6, "gross"),
        (Limits(net=0.05), 6, "net"),
    ],
)
def test_gate(limits, q, reason):
    b = Simulator(1000, limits)
    b.advance(day(1))
    assert b.submit(Order("x", "A", q)).reason == reason
    assert not b.open


def test_loss_carry_disconnect_kill_and_gap_recheck():
    b = Simulator(1000, Limits(shorts=True), commission_bps=0, borrow_bps=252)
    b.advance(day(1))
    b.submit(Order("x", "A", -8))
    b.advance(day(2))
    assert b.advance(day(3, 11, borrow=False)).borrow == pytest.approx(0.008)
    assert b.alert == "recall"
    for s in (day(2), Session(day(4).close, {}), Session(day(4).close, day(1).quotes)):
        with pytest.raises(ValueError):
            b.advance(s)
        assert not b.connected
    assert b.submit(Order("off", "A", 1)).reason == "locked"
    b.advance(day(4, 30))
    assert b.paused and b.alert == "loss"
    c = Simulator(100)
    c.advance(day(1))
    c.submit(Order("q", "A", 9))
    c.advance(day(2, 15))
    assert c.last["q"].reason == "cash"
    c.submit(Order("r", "A", 1))
    c.kill()
    assert c.killed and not c.open


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Action(0),
        lambda: Action(2, 0, 1),
        lambda: Limits(gross=2),
        lambda: Contract("", "x"),
        lambda: day(1, 0),
        lambda: day(1, None),
        lambda: day(1, v=-1),
        lambda: Order("x", "A", 0),
        lambda: Order("x", "A", 1, "limit"),
        lambda: Simulator(-1),
    ],
)
def test_invalid(factory):
    with pytest.raises(ValueError):
        factory()


@given(
    st.lists(
        st.tuples(st.integers(-20, 20).filter(bool), st.integers(1, 200)),
        min_size=1,
        max_size=40,
    )
)
def test_basis_conservation(trades):
    pos = Position()
    realised = cash = 0.0
    for q, p in trades:
        cash -= q * p
        realised += pos.apply(q, p)
        assert cash + p * pos.shares == pytest.approx(
            realised + pos.shares * (p - pos.basis), abs=1e-8
        )


def test_controlled_equal_account_paths():
    prices = pd.DataFrame(
        {"A": [10.0, 10.0, 11.0, 12.0]}, index=pd.date_range("2024-01-01", periods=4)
    )

    def frame(x):
        return pd.DataFrame(x, index=prices.index, columns=prices.columns)

    tape = MarketTape(
        prices, frame(1e7), frame("active"), frame(True), frame(True), frame(np.nan)
    )
    spec = Strategy("buy_hold")
    fixed = backtest(prices, spec, Costs(0, 0), initial_equity=100)
    life = simulate(
        tape,
        spec,
        Execution(trade_bps=0, impact_bps=0, min_adv_sessions=1),
        initial_equity=100,
    )
    b = Simulator(100, commission_bps=0)
    b.advance(day(1))
    b.submit(Order("entry", "A", 10))
    path = [b.advance(day(i + 2, p)).equity for i, p in enumerate([10, 11, 12])]
    assert path == [100, 110, 120]
    for result in (fixed, life):
        np.testing.assert_allclose(result.daily.equity, path)
