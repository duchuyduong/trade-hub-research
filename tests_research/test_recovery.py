"""Recovery identity, exact decimals, bounded reads and independent action checks."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trade_hub.data.corporate_actions import reconstruct_track, share_wealth_reference
from trade_hub.data.recovery import (
    RecoveryConfig,
    quoted,
    readonly_recovery,
)
from trade_hub.data.recovery_audit import audit_prices, local_connection


class Cursor:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, args=None):
        self.connection.calls.append(sql)

    def fetchone(self):
        return self.connection.identity


class Connection:
    def __init__(self, identity):
        self.identity = identity
        self.calls = []
        self.closed = False
        self.rolled_back = False

    def cursor(self):
        return Cursor(self)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "bad",
    ["datadir", "socket", "readonly", "isolation", "active", "database", "server"],
)
def test_recovery_fails_closed_on_identity_or_transaction_mismatch(bad, tmp_path):
    socket = tmp_path / "recovery.sock"
    data = tmp_path / "recovery"
    identity = [
        "10.4.28-MariaDB",
        str(data),
        str(socket),
        1,
        "REPEATABLE-READ",
        1,
        "stocks_data",
    ]
    offsets = {
        "datadir": 1,
        "socket": 2,
        "readonly": 3,
        "isolation": 4,
        "active": 5,
        "database": 6,
        "server": 0,
    }
    identity[offsets[bad]] = 0 if bad in {"readonly", "active"} else "wrong"
    connection = Connection(tuple(identity))
    with pytest.raises(ValueError, match="verification"):
        with readonly_recovery(
            RecoveryConfig(socket, data), connect=lambda **kwargs: connection
        ):
            pytest.fail("application-table access must not be reached")
    assert connection.closed and connection.rolled_back
    assert all(
        sql.startswith(("SET SESSION", "START TRANSACTION", "SELECT @@"))
        for sql in connection.calls
    )


def test_recovery_requires_readonly_before_identity_and_rolls_back(tmp_path):
    config = RecoveryConfig(tmp_path / "sock", tmp_path / "data")
    connection = Connection(
        (
            "10.4.28-MariaDB",
            str(config.expected_datadir),
            str(config.socket),
            1,
            "REPEATABLE-READ",
            1,
            "stocks_data",
        )
    )
    with readonly_recovery(config, connect=lambda **kwargs: connection) as (
        _,
        identity,
    ):
        assert identity["transaction_read_only"] is True
    assert connection.calls[1] == "SET SESSION TRANSACTION READ ONLY"
    assert "WITH CONSISTENT SNAPSHOT, READ ONLY" in connection.calls[2]
    assert connection.closed and connection.rolled_back


@pytest.mark.parametrize("name", ["x; DROP TABLE x", "x`", "../data", ""])
def test_untrusted_identifiers_cannot_enter_queries(name):
    with pytest.raises(ValueError):
        quoted(name)


def raw_track(close, dividends, splits, dates=None):
    return pd.DataFrame(
        {
            "symbol": ["A"] * len(close),
            "fiscal_date_ending": dates
            if dates is not None
            else pd.bdate_range("2020-01-01", periods=len(close)),
            "close": close,
            "dividend_amount": dividends,
            "split_coefficient": splits,
        }
    )


def test_split_dividend_same_day_and_reverse_split_reference():
    close = [Decimal("100"), Decimal("49"), Decimal("48"), Decimal("480")]
    dividends = [Decimal(0), Decimal(1), Decimal(0), Decimal(0)]
    splits = [Decimal(1), Decimal(2), Decimal(1), Decimal(".1")]
    raw = raw_track(close, dividends, splits)
    actual = reconstruct_track(raw, pd.DatetimeIndex(raw.fiscal_date_ending))
    expected = share_wealth_reference(close, dividends, splits)
    np.testing.assert_allclose(actual.total_return_index, [float(x) for x in expected])
    assert actual.total_gross_return.iloc[1] == 1
    assert actual.total_gross_return.iloc[-1] == 1
    assert actual.split_gross_return.iloc[1] == 0.98


def test_gap_is_not_a_one_day_return_or_continuous_wealth():
    calendar = pd.bdate_range("2020-01-01", periods=5)
    raw = raw_track([100, 110, 200], [0, 0, 1], [1, 1, 1], calendar[[0, 1, 4]])
    actual = reconstruct_track(raw, calendar)
    assert np.isnan(actual.total_gross_return.iloc[-1])
    assert actual.segment.tolist() == [1, 1, 2]
    assert actual.total_return_index.iloc[-1] == 100
    assert actual.session_distance.iloc[-1] == 3


def test_future_action_does_not_rewrite_past_forward_index():
    raw = raw_track([100, 101, 25], [0, 0, 0], [1.0, 1.0, 4.0])
    cal = pd.DatetimeIndex(raw.fiscal_date_ending)
    before = reconstruct_track(raw.iloc[:2], cal)
    after = reconstruct_track(raw, cal)
    np.testing.assert_allclose(
        before.total_return_index, after.total_return_index.iloc[:2]
    )
    raw.loc[2, "split_coefficient"] = 4.000004
    changed = reconstruct_track(raw, cal)
    assert (
        changed.split_coefficient.iloc[-1] == 4.000004
        and changed.near_rational_split.iloc[-1]
    )


@settings(max_examples=30, deadline=None, derandomize=True)
@given(st.lists(st.integers(10, 10000), min_size=2, max_size=25))
def test_decimal_share_ledger_matches_forward_compounding(prices):
    close = [Decimal(x) / 100 for x in prices]
    div = [Decimal(".01")] * len(close)
    split = [Decimal(1)] * len(close)
    raw = raw_track(close, div, split)
    result = reconstruct_track(raw, pd.DatetimeIndex(raw.fiscal_date_ending))
    expected = share_wealth_reference(close, div, split)
    np.testing.assert_allclose(
        result.total_return_index, np.array(expected, dtype=float), rtol=1e-12
    )


def test_out_of_core_conflict_and_identical_duplicate_audit(tmp_path):
    output = tmp_path / "audit"
    output.mkdir()
    connection = local_connection(output)
    try:
        data = pa.table(
            {
                "DailyAdjustedID": [1, 2, 3, 4, 5],
                "fiscal_date_ending": [
                    date(2020, 1, 2),
                    date(2020, 1, 2),
                    date(2020, 1, 3),
                    date(2020, 1, 3),
                    date(2020, 1, 6),
                ],
                "symbol": ["A"] * 5,
                "open": [100, 100, 101, 101, 0],
                "high": [102, 102, 103, 103, 2],
                "low": [99, 99, 100, 100, 0],
                "close": [101, 101, 102, 103, 1],
                "volume": [100] * 5,
                "dividend_amount": [0] * 5,
                "split_coefficient": [1] * 5,
            }
        )
        connection.register("raw", data)
        report = audit_prices(connection, output)
        assert report["duplicate_extra_rows"] == 2 and report["conflicting_keys"] == 1
        assert report["canonical_rows"] == 1 and report["invalid_raw_rows"] == 1
        assert pd.read_parquet(
            output / "canonical-daily.parquet"
        ).DailyAdjustedID.tolist() == [1]
    finally:
        connection.close()


def test_null_natural_keys_are_retained_in_rejections_not_lost_by_join(tmp_path):
    connection = local_connection(tmp_path)
    try:
        rows = []
        for key, symbol, day in (
            (1, "A", date(2020, 1, 2)),
            (2, None, date(2020, 1, 3)),
            (3, "A", None),
        ):
            rows.append(
                {
                    "DailyAdjustedID": key,
                    "symbol": symbol,
                    "fiscal_date_ending": day,
                    "open": 100,
                    "high": 101,
                    "low": 99,
                    "close": 100,
                    "volume": 100,
                    "dividend_amount": 0,
                    "split_coefficient": 1,
                }
            )
        connection.register("raw", pa.Table.from_pylist(rows))
        report = audit_prices(connection, tmp_path)
        rejected = pd.read_parquet(tmp_path / "rejected-daily.parquet")
        assert report["invalid_raw_rows"] == 2 and report["canonical_rows"] == 1
        assert set(rejected.DailyAdjustedID) == {2, 3}
        assert rejected.invalid_values.all()
    finally:
        connection.close()
