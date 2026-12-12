"""End-to-end CLI parsing and output contracts using deterministic local fixtures."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import pandas as pd
import pytest

from trade_hub.data import __main__ as data_cli
from trade_hub.data.ingestion import Request, Snapshot, SnapshotStore
from trade_hub.research import __main__ as fixed_cli
from trade_hub.research import industry_study, lifecycle


def test_provider_cli_mocked_fetch_and_export(tmp_path, monkeypatch):
    db = tmp_path / "snapshots.sqlite3"
    out = tmp_path / "bars.csv"
    row = {
        "1. open": "100",
        "2. high": "110",
        "3. low": "95",
        "4. close": "105",
        "5. adjusted close": "50",
        "6. volume": "1000",
        "7. dividend amount": "0",
        "8. split coefficient": "2",
    }
    raw = json.dumps({"Time Series (Daily)": {"2024-01-01": row}}).encode()

    class MockProvider:
        async def fetch_many(self, requests):
            return [
                Snapshot(r, datetime(2024, 1, 2, tzinfo=UTC), raw) for r in requests
            ]

    monkeypatch.setattr(data_cli.Provider, "from_env", lambda **kw: MockProvider())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ingest",
            "fetch",
            "--db",
            str(db),
            "--endpoint",
            "TIME_SERIES_DAILY_ADJUSTED",
            "--symbols",
            "A",
        ],
    )
    data_cli.main()
    assert (
        SnapshotStore(db).as_of(
            Request("TIME_SERIES_DAILY_ADJUSTED", "A"), datetime(2024, 1, 3, tzinfo=UTC)
        )
        is not None
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ingest",
            "export-daily",
            "--db",
            str(db),
            "--symbols",
            "A",
            "--as-of",
            "2024-01-03T00:00:00+00:00",
            "--output",
            str(out),
        ],
    )
    data_cli.main()
    df = pd.read_csv(out)
    assert df.adjusted_close.tolist() == [50]
    assert df.split.tolist() == [2]
    with pytest.raises(FileExistsError):
        data_cli.main()


def test_fixed_cli_dispatches_synthetic(tmp_path, monkeypatch):
    def run(prices, output, source, *args):
        assert (
            prices.shape == (900, 12)
            and output == tmp_path / "fixed"
            and source["empirical"] is False
        )
        return []

    monkeypatch.setattr(fixed_cli, "run_suite", run)
    monkeypatch.setattr(
        sys, "argv", ["research", "--synthetic", "--output", str(tmp_path / "fixed")]
    )
    fixed_cli.main()


def test_lifecycle_cli_dispatches_synthetic(tmp_path, monkeypatch):
    def run(tape, book, output, source):
        tape.validate()
        assert book is not None and source["empirical"] is False
        return []

    monkeypatch.setattr(lifecycle, "run_market_suite", run)
    monkeypatch.setattr(
        sys, "argv", ["lifecycle", "--synthetic", "--output", str(tmp_path / "life")]
    )
    lifecycle.main()


def test_industry_cli_manifest_and_factor_integration(tmp_path, monkeypatch):
    import numpy as np

    archive = tmp_path / "source.zip"
    factors = tmp_path / "factors.zip"
    archive.write_bytes(b"fixture")
    factors.write_bytes(b"fixture2")
    dates = pd.bdate_range("2020-01-01", periods=30)
    rng = np.random.default_rng(42)
    ret = pd.DataFrame(
        rng.normal(0, 0.01, (30, 12)), index=dates, columns=[f"S{i}" for i in range(12)]
    )
    ff = pd.DataFrame(
        rng.normal(0, 0.01, (30, 4)),
        index=dates,
        columns=["Mkt-RF", "SMB", "HML", "RF"],
    )
    monkeypatch.setattr(industry_study, "parse_archive", lambda data: ret)
    monkeypatch.setattr(industry_study, "parse_factors", lambda data: ff)

    def run(prices, output, source, **kwargs):
        assert (
            source["kind"] == "historical_industry_research_portfolios"
            and "factor_archive" in source
        )
        folder = output / "development" / "cost_5bps" / "momentum"
        folder.mkdir(parents=True)
        ret.iloc[:, 0].rename("return").to_csv(folder / "daily.csv", index_label="date")
        return [{"phase": "development", "trade_bps": 5.0, "strategy": "momentum"}]

    monkeypatch.setattr(industry_study, "run_suite", run)
    out = tmp_path / "industry"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "industry",
            "--archive",
            str(archive),
            "--factor-archive",
            str(factors),
            "--output",
            str(out),
        ],
    )
    industry_study.main()
    assert (out / "factor_diagnostics.csv").is_file()


def test_lifecycle_suite_artifacts(tmp_path, monkeypatch):
    tape, book = lifecycle.synthetic_market()
    # The complete 96-run suite is also executed outside pytest. Here exercise
    # the real artifact-writing path with one fixed benchmark and both filings.
    from trade_hub.research.engine import Strategy

    monkeypatch.setattr(
        lifecycle, "strategies", lambda: (Strategy("buy_hold", lookback=20, skip=0),)
    )
    # Shorten to a valid contiguous subset for a fast unit-level artifact test.
    from dataclasses import fields

    from trade_hub.research.market import MarketTape

    tape = MarketTape(
        **{f.name: getattr(tape, f.name).iloc[:140] for f in fields(MarketTape)}
    )
    rows = lifecycle.run_market_suite(
        tape, book, tmp_path / "run", {"kind": "synthetic", "empirical": False}
    )
    assert len(rows) == 18
    assert len(list((tmp_path / "run").glob("*/*/*/daily.csv"))) == 18
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert (
        len(manifest["panel_hashes"]) == 6 and manifest["source"]["empirical"] is False
    )
