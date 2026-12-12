"""Adversarial ingestion, configuration, provenance and signal regressions."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from trade_hub.data.ingestion import (
    Provider,
    ProviderError,
    Request,
    RetryableError,
    Snapshot,
    SnapshotStore,
)
from trade_hub.research.__main__ import run_suite, synthetic_prices
from trade_hub.research.allocations import beta_neutral, market_betas
from trade_hub.research.engine import Costs, Strategy, target_weights
from trade_hub.research.market import Execution
from trade_hub.research.provenance import experiment_record


@pytest.mark.parametrize(
    "field,value",
    [
        ("6. volume", "1.5"),
        ("6. volume", "nan"),
        ("8. split coefficient", "0"),
        ("7. dividend amount", "-1"),
        ("2. high", "90"),
        ("3. low", "120"),
    ],
)
def test_bad_bar_cannot_be_accepted_as_snapshot(field, value):
    row = {
        "1. open": "100",
        "2. high": "110",
        "3. low": "95",
        "4. close": "105",
        "5. adjusted close": "52.5",
        "6. volume": "1000",
        "7. dividend amount": "1",
        "8. split coefficient": "2",
    }
    row[field] = value
    with pytest.raises(ProviderError, match="malformed"):
        Snapshot(
            Request("TIME_SERIES_DAILY_ADJUSTED", "A"),
            datetime.now(UTC),
            json.dumps({"Time Series (Daily)": {"2024-01-01": row}}).encode(),
        )


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("TIME_SERIES_DAILY_ADJUSTED", {"Time Series (Daily)": {"2024-01-01": {}}}),
        ("TIME_SERIES_MONTHLY_ADJUSTED", {"Monthly Adjusted Time Series": [1]}),
        ("BALANCE_SHEET", {"annualReports": [{}]}),
        ("INCOME_STATEMENT", {"annualReports": {"fiscalDateEnding": "2023-12-31"}}),
        (
            "CASH_FLOW",
            {
                "annualReports": [
                    {"fiscalDateEnding": "2023-12-31", "reportedCurrency": "USD"}
                ],
                "symbol": "B",
            },
        ),
        ("TIME_SERIES_DAILY_ADJUSTED", {"Time Series (Daily)": [1]}),
    ],
)
def test_endpoint_shape_and_security_identity(endpoint, body):
    with pytest.raises(ProviderError):
        Snapshot(Request(endpoint, "A"), datetime.now(UTC), json.dumps(body).encode())


class FakeHTTPResponse:
    """Async response fixture tracking cancellation and resource cleanup."""

    def __init__(self, status=200, chunks=(b'{"Symbol":"A"}',), blocked=False):
        self.status = status
        self.chunks = chunks
        self.blocked = blocked
        self.closed = False
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def iter_chunked(self, size):
        assert size == 64 * 1024
        if self.blocked:
            await asyncio.Event().wait()
        for chunk in self.chunks:
            yield chunk


def fake_http(monkeypatch, response, error=None):
    from trade_hub.data import ingestion

    class Session:
        closed = False

        def __init__(self, **kwargs):
            assert kwargs["timeout"].total > 0 and kwargs["trust_env"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            Session.closed = True

        def get(self, url, **kwargs):
            assert url == ingestion.BASE_URL and kwargs["allow_redirects"] is False
            if error:
                raise error
            return response

    monkeypatch.setattr(ingestion.aiohttp, "ClientSession", Session)
    return Session


def test_redirect_never_forwards_parameters(monkeypatch):
    from trade_hub.data.ingestion import default_transport

    response = FakeHTTPResponse(302)
    session = fake_http(monkeypatch, response)
    with pytest.raises(ProviderError, match="redirect refused"):
        asyncio.run(default_transport({"apikey": "test-only"}, 1))
    assert response.closed and session.closed


def test_transport_timeout_is_bounded_and_sanitised():
    async def never(_params, _timeout):
        await asyncio.Event().wait()
        return b""

    async def run():
        client = Provider("test-only", attempts=1, timeout=0.01, transport=never)
        with pytest.raises(RetryableError, match="timed out") as exc:
            await client.fetch(Request("OVERVIEW", "A"))
        assert "test-only" not in str(exc.value)

    asyncio.run(run())


def test_request_pacing_counts_retries_and_parallel_starts():
    starts = []

    async def transport(params, _timeout):
        starts.append(asyncio.get_running_loop().time())
        return json.dumps({"Symbol": params["symbol"]}).encode()

    async def run():
        p = Provider(
            "test-only", requests_per_minute=3000, concurrency=3, transport=transport
        )
        await p.fetch_many(Request("OVERVIEW", str(i)) for i in range(4))

    asyncio.run(run())
    assert np.diff(starts).min() >= 0.018


def test_sqlite_read_only_and_corruption_detection(tmp_path):
    path = tmp_path / "db.sqlite3"
    store = SnapshotStore(path)
    r = Request("OVERVIEW", "A")
    stamp = datetime(2024, 1, 1, tzinfo=UTC)
    snap = Snapshot(r, stamp, b'{"Symbol":"A"}')
    store.write([snap])
    before = path.read_bytes()
    ro = SnapshotStore(path, read_only=True)
    assert ro.as_of(r, stamp) == snap
    with pytest.raises(ValueError, match="read-only"):
        ro.write([snap])
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE snapshots SET digest=?", ("0" * 64,))
    with pytest.raises(ValueError, match="hash mismatch"):
        store.as_of(r, stamp)
    with pytest.raises(FileNotFoundError):
        SnapshotStore(tmp_path / "absent.sqlite3", read_only=True)
    assert not (tmp_path / "absent.sqlite3").exists()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Strategy("momentum", lookback=2.5),
        lambda: Strategy("momentum", holdings=True),
        lambda: Costs(sessions=252.0),
        lambda: Execution(adv_window=20.5),
        lambda: Provider("test-only", attempts=1.5),
    ],
)
def test_integer_parameters_fail_at_boundary(factory):
    with pytest.raises(ValueError):
        factory()


def test_failed_experiment_keeps_plan_and_propagates(tmp_path, monkeypatch):
    from trade_hub.research import __main__ as cli

    def fail(*args, **kwargs):
        raise RuntimeError("sensitive failure detail")

    monkeypatch.setattr(cli, "backtest", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError):
        run_suite(synthetic_prices(), output, {"kind": "synthetic"}, (5,))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["error_type"] == "RuntimeError"
    assert len(manifest["strategies"]) == 14
    assert "sensitive failure detail" not in (output / "manifest.json").read_text()
    with pytest.raises(FileExistsError):
        with experiment_record(output, {}):
            pass


def test_beta_inputs_cannot_silently_return_nan():
    r = pd.DataFrame([[0, np.nan], [0, 0.1]])
    with pytest.raises(ValueError):
        market_betas(r)
    with pytest.raises(ValueError):
        beta_neutral(pd.Series([np.nan, 0]), r.fillna(0))


def test_fip_continuity_and_skip_have_hand_calculated_order():
    # Both winners gain; A gains on every day, B in one jump and loses twice.
    # Both losers decline; C declines every day, D in one jump and gains twice.
    p = pd.DataFrame(
        [[100] * 4, [101, 99, 99, 101], [102, 98, 98, 102], [103, 110, 97, 90]],
        columns=list("ABCD"),
    )
    w = target_weights(p, Strategy("fip_combined", lookback=3, skip=0, holdings=1))
    assert w.tolist() == [0.5, 0, -0.5, 0]
    shock = pd.concat(
        [p, p.iloc[[-1]] * pd.Series([0.01, 100, 100, 0.01], index=p.columns)],
        ignore_index=True,
    )
    skipped = target_weights(
        shock, Strategy("fip_combined", lookback=3, skip=1, holdings=1)
    )
    pd.testing.assert_series_equal(w, skipped)


@pytest.mark.parametrize("status,retry", [(401, False), (429, True), (503, True)])
def test_default_transport_http_errors_do_not_expose_urls(monkeypatch, status, retry):
    from trade_hub.data.ingestion import default_transport

    response = FakeHTTPResponse(status)
    session = fake_http(monkeypatch, response)
    with pytest.raises(RetryableError if retry else ProviderError) as exc:
        asyncio.run(default_transport({"apikey": "test-only"}, 1))
    assert "test-only" not in str(exc.value)
    assert response.closed and session.closed


def test_default_transport_bounded_read_and_network_error(monkeypatch):
    from trade_hub.data import ingestion

    monkeypatch.setattr(ingestion, "MAX_BYTES", 10)
    response = FakeHTTPResponse(chunks=(b"123456", b"789012"))
    session = fake_http(monkeypatch, response)
    with pytest.raises(ProviderError, match="size limit"):
        asyncio.run(ingestion.default_transport({}, 1))
    assert response.closed and session.closed
    fake_http(
        monkeypatch,
        response,
        error=ingestion.aiohttp.ClientConnectionError("test-only"),
    )
    with pytest.raises(RetryableError, match="transport unavailable"):
        asyncio.run(ingestion.default_transport({}, 1))


def test_native_http_cancellation_closes_before_retry(monkeypatch):
    response = FakeHTTPResponse(blocked=True)
    session = fake_http(monkeypatch, response)

    async def run():
        client = Provider("test-only", timeout=0.01, attempts=1)
        with pytest.raises(RetryableError):
            await client.fetch(Request("OVERVIEW", "A"))
        assert response.closed and session.closed
        # Cancellation leaves no HTTP coroutine running when the slot is released.
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(run())


def test_native_http_streams_complete_payload(monkeypatch):
    from trade_hub.data.ingestion import default_transport

    response = FakeHTTPResponse(chunks=(b'{"Symbol":', b'"A"}'))
    session = fake_http(monkeypatch, response)
    assert asyncio.run(default_transport({}, 1)) == b'{"Symbol":"A"}'
    assert response.closed and session.closed


def test_serialised_concurrent_idempotent_transactions(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "shared.sqlite3"
    store = SnapshotStore(path)
    snap = Snapshot(
        Request("OVERVIEW", "A"), datetime(2024, 1, 1, tzinfo=UTC), b'{"Symbol":"A"}'
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(lambda _: store.write([snap]), range(8)))
    assert sum(counts) == 1
    assert store.as_of(snap.request, snap.observed_at) == snap


def test_degenerate_beta_projection_and_nonfinite_weights():
    r = pd.DataFrame(np.zeros((5, 2)), columns=["A", "B"])
    w = pd.Series([0.5, -0.5], index=r.columns)
    assert beta_neutral(w, r).abs().sum() == 0
    w.iloc[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        beta_neutral(w, r)


def test_nullable_market_flags_keep_boolean_semantics():
    from dataclasses import replace

    from trade_hub.research.lifecycle import synthetic_market
    from trade_hub.research.market import simulate

    tape, _ = synthetic_market()
    nullable = replace(
        tape, member=tape.member.astype("boolean"), borrow=tape.borrow.astype("boolean")
    )
    a = simulate(tape, Strategy("buy_hold"))
    b = simulate(nullable, Strategy("buy_hold"))
    pd.testing.assert_frame_equal(a.daily, b.daily)
    nullable.member.iloc[0, 0] = pd.NA
    with pytest.raises(ValueError, match="boolean"):
        nullable.validate()


def test_fip_blend_ranks_before_filter_and_uses_average_ties() -> None:
    # A and D have ID=-1, B and E have ID=-0.75. C and F are
    # ineligible (ID=0) but separate their directional ranks.
    prices = pd.DataFrame(
        {
            "A": [100, 101, 102, 103, 104],
            "B": [100, 110, 120, 130, 130],
            "C": [100, 130, 110, 130, 120],
            "D": [100, 99, 98, 97, 96],
            "E": [100, 90, 80, 70, 70],
            "F": [100, 70, 90, 70, 80],
        }
    )

    def select(kind: str) -> list[float]:
        return target_weights(
            prices, Strategy(kind, lookback=4, skip=0, holdings=1)
        ).tolist()

    assert select("fip_combined") == [0.5, 0, 0, -0.5, 0, 0]
    # Average ID ranks 1.5 and 3.5 give tied sums 4.5. Stable order
    # favours A on the long side and D on the short side.
    assert select("fip_momentum") == [0.5, 0, 0, -0.5, 0, 0]
    prices["G"] = [100, 120, 110, 120, 115]
    prices["H"] = [100, 80, 90, 80, 85]
    assert select("fip_momentum") == [0, 0.5, 0, 0, -0.5, 0, 0, 0]
