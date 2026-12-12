"""Transport, validation, vintage and transactional regression tests (no network)."""

import asyncio
import json
from datetime import UTC, datetime

import pytest

from trade_hub.data.ingestion import (
    Provider,
    ProviderError,
    Request,
    RetryableError,
    Snapshot,
    SnapshotStore,
    daily_bars,
)


def bar_fields():
    return {
        "1. open": "100",
        "2. high": "110",
        "3. low": "95",
        "4. close": "105",
        "5. adjusted close": "52.5",
        "6. volume": "1000",
        "7. dividend amount": "0.25",
        "8. split coefficient": "2",
    }


def payload(symbol="A", value=1):
    return json.dumps({"Symbol": symbol, "MarketCapitalization": str(value)}).encode()


def stamp(day):
    return datetime(2024, 1, day, tzinfo=UTC)


def test_all_provider_endpoints():
    responses = {
        "OVERVIEW": payload(),
        "TIME_SERIES_DAILY_ADJUSTED": json.dumps(
            {"Time Series (Daily)": {"2024-01-01": bar_fields()}}
        ).encode(),
        "TIME_SERIES_MONTHLY_ADJUSTED": json.dumps(
            {"Monthly Adjusted Time Series": {"2024-01-01": bar_fields()}}
        ).encode(),
        "INCOME_STATEMENT": b'{"annualReports":[{"fiscalDateEnding":"2023-12-31","reportedCurrency":"USD"}]}',
        "BALANCE_SHEET": b'{"annualReports":[{"fiscalDateEnding":"2023-12-31","reportedCurrency":"USD"}]}',
        "CASH_FLOW": b'{"annualReports":[{"fiscalDateEnding":"2023-12-31","reportedCurrency":"USD"}]}',
        "LISTING_STATUS": b"symbol,name,exchange,assetType,ipoDate,delistingDate,status\nA,A,NYSE,Stock,2000-01-01,null,Active\n",
    }
    for endpoint, body in responses.items():
        request = Request(endpoint, "" if endpoint == "LISTING_STATUS" else "A")
        assert len(Snapshot(request, stamp(1), body).digest) == 64
        assert request.parameters()["function"] == endpoint


@pytest.mark.parametrize(
    "body",
    [
        b"{}",
        b"oops",
        b'{"Error Message":"secret"}',
        b'{"Symbol":"B"}',
        b'{"Information":"premium"}',
    ],
)
def test_invalid_provider_response(body):
    with pytest.raises(ProviderError) as e:
        Snapshot(Request("OVERVIEW", "A"), stamp(1), body)
    assert "secret" not in str(e.value)


def test_no_secret_in_error_and_transient_retry(monkeypatch):
    calls = []

    async def transport(params, timeout):
        calls.append(params)
        if len(calls) == 1:
            raise RetryableError("temporary")
        return payload(params["symbol"])

    async def fast_sleep(_seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    async def run():
        provider = Provider(
            "fake-test-key", requests_per_minute=600, transport=transport
        )
        snap = await provider.fetch(Request("OVERVIEW", "A"))
        assert snap.request.symbol == "A"

    asyncio.run(run())
    assert len(calls) == 2 and calls[0]["apikey"] == "fake-test-key"


def test_fetch_many_is_bounded_deduplicated_and_propagates_errors():
    active = peak = 0
    calls = []

    async def transport(params, _timeout):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.002)
            calls.append(params["symbol"])
            if params["symbol"] == "FAIL":
                raise ProviderError("test failure")
            return payload(params["symbol"])
        finally:
            active -= 1

    async def run():
        p = Provider(
            "test-only", concurrency=2, requests_per_minute=1e8, transport=transport
        )
        requests = [Request("OVERVIEW", s) for s in ("A", "B", "A", "C", "D")]
        result = await p.fetch_many(requests)
        assert [x.request.symbol for x in result] == ["A", "B", "C", "D"]
        with pytest.raises(ProviderError):
            await p.fetch_many([Request("OVERVIEW", "FAIL"), Request("OVERVIEW", "E")])

    asyncio.run(run())
    assert peak <= 2 and calls.count("A") == 1 and active == 0


def test_atomic_idempotence_and_asof(tmp_path):
    store = SnapshotStore(tmp_path / "local.sqlite3")
    a = Request("OVERVIEW", "A")
    b = Request("OVERVIEW", "B")
    old = Snapshot(a, stamp(1), payload("A", 1))
    new = Snapshot(a, stamp(3), payload("A", 2))
    assert store.write([old, new]) == 2
    assert store.write([old, new]) == 0
    assert store.as_of(a, stamp(2)) == old
    assert store.as_of(a, stamp(3)) == new
    assert store.as_of(b, stamp(3)) is None
    with pytest.raises(ValueError, match="conflicting"):
        store.write(
            [
                Snapshot(b, stamp(2), payload("B")),
                Snapshot(a, stamp(1), payload("A", 3)),
            ]
        )
    assert store.as_of(b, stamp(3)) is None


def test_timestamp_cutoff_microseconds(tmp_path):
    r = Request("OVERVIEW", "A")
    store = SnapshotStore(tmp_path / "local.sqlite3")
    later = Snapshot(r, stamp(1).replace(microsecond=1), payload())
    store.write([later])
    assert store.as_of(r, stamp(1)) is None
    assert store.as_of(r, later.observed_at) == later


def test_daily_bar_preserves_corporate_actions():
    row = {
        "1. open": "100",
        "2. high": "110",
        "3. low": "95",
        "4. close": "105",
        "5. adjusted close": "52.5",
        "6. volume": "1000",
        "7. dividend amount": "0.25",
        "8. split coefficient": "2",
    }
    r = Request("TIME_SERIES_DAILY_ADJUSTED", "A")
    snap = Snapshot(
        r, stamp(2), json.dumps({"Time Series (Daily)": {"2024-01-01": row}}).encode()
    )
    (bar,) = daily_bars(snap)
    assert (bar.close, bar.adjusted_close, bar.split, bar.dividend, bar.volume) == (
        105,
        52.5,
        2,
        0.25,
        1000,
    )
    row["3. low"] = "999"
    # Reject invalid corporate-action bars before a snapshot can be stored.
    with pytest.raises(ProviderError):
        Snapshot(
            r,
            stamp(2),
            json.dumps({"Time Series (Daily)": {"2024-01-01": row}}).encode(),
        )


def test_provider_requires_new_key(monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="required"):
        Provider.from_env()


def test_listings_preserve_delisted_and_nonstock_records():
    from trade_hub.data.ingestion import listings

    raw = (
        b"symbol,name,exchange,assetType,ipoDate,delistingDate,status\n"
        b"A,A Corp,NYSE,Stock,2000-01-01,2023-01-01,Delisted\n"
        b"B,B Fund,NASDAQ,ETF,2015-01-01,null,Active\n"
    )
    result = listings(
        Snapshot(Request("LISTING_STATUS", state="delisted"), stamp(1), raw)
    )
    assert result[0].delisting_date is not None and result[1].asset_type == "ETF"
    assert result[1].delisting_date is None


def test_scheduled_restart_and_calendar_export(tmp_path):
    from datetime import date

    import pandas as pd

    from trade_hub.data.batches import acquire, export_sessions, schedule

    daily = Request("TIME_SERIES_DAILY_ADJUSTED", "A")
    overview = Request("OVERVIEW", "A")
    seen = []

    class Fake:
        async def fetch_many(self, requests):
            seen.extend(requests)
            if len(seen) == 2:
                raise TimeoutError
            return [
                Snapshot(
                    r,
                    stamp(2),
                    payload()
                    if r == overview
                    else json.dumps(
                        {"Time Series (Daily)": {"2024-01-01": bar_fields()}}
                    ).encode(),
                )
                for r in requests
            ]

    store = SnapshotStore(tmp_path / "raw.sqlite")
    with pytest.raises(TimeoutError):
        asyncio.run(acquire(Fake(), store, [daily, overview], stamp(1), batch_size=1))
    asyncio.run(schedule(Fake(), store, [daily, overview, overview], [stamp(1)]))
    assert seen == [daily, overview, overview]
    out = tmp_path / "output"
    assert export_sessions(
        store, daily, stamp(3), [date(2024, 1, i) for i in (1, 2)], out
    ) == [date(2024, 1, 2)]
    assert pd.read_parquet(out / "bars.parquet").split.tolist() == [2]
    assert (
        json.loads((out / "manifest.json").read_text())["source_sha256"]
        == store.as_of(daily, stamp(2)).digest
    )
    with pytest.raises(ValueError):
        asyncio.run(schedule(Fake(), store, [daily], [stamp(2), stamp(1)]))
    with pytest.raises(ValueError):
        asyncio.run(acquire(Fake(), store, [daily], stamp(1), batch_size=0))
    with pytest.raises(ValueError):
        export_sessions(store, daily, stamp(1), [date(2024, 1, 1)], out)
    with pytest.raises(ValueError):
        export_sessions(store, daily, stamp(1), [], out)


def test_empty_calendar_intersection_retains_schema_and_reports_all_gaps(tmp_path):
    from datetime import date

    import pyarrow.parquet as pq

    from trade_hub.data.batches import export_sessions

    r = Request("TIME_SERIES_DAILY_ADJUSTED", "A")
    store = SnapshotStore(tmp_path / "snap.db")
    store.write(
        [
            Snapshot(
                r,
                stamp(2),
                json.dumps(
                    {"Time Series (Daily)": {"2024-01-01": bar_fields()}}
                ).encode(),
            )
        ]
    )
    export_sessions(store, r, stamp(3), [date(2024, 1, 1)], tmp_path / "full")
    gap = [date(2024, 1, 2)]
    assert export_sessions(store, r, stamp(3), gap, tmp_path / "empty") == gap
    empty = pq.read_table(tmp_path / "empty/bars.parquet")
    assert empty.num_rows == 0
    assert empty.schema == pq.read_schema(tmp_path / "full/bars.parquet")
    assert len(empty.schema) == 9
    assert json.loads((tmp_path / "empty/manifest.json").read_text())["missing"] == [
        "2024-01-02"
    ]


def test_duplicate_session_keys_never_silently_overwrite():
    row = json.dumps(bar_fields())
    data = '{"Time Series (Daily)":{"2024-01-01":' + row + ',"2024-01-01":' + row + "}}"
    with pytest.raises(ProviderError, match="malformed"):
        Snapshot(Request("TIME_SERIES_DAILY_ADJUSTED", "A"), stamp(2), data.encode())
