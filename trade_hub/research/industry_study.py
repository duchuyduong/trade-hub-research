"""Independent industry-portfolio research experiment (not individual-stock execution).

The source is downloaded from its originator when explicitly requested; raw data
are not bundled or committed. The research inputs are revised historical series,
not historical point-in-time snapshots. A cost scenario is hypothetical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from .__main__ import run_suite
from .factor_model import factor_regression
from .provenance import experiment_record

SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip"
FACTOR_SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
MAX_SIZE = 20_000_000
# Chosen in advance as a finite, contiguous pre-2025 period, not by returns.
FIRST = "2000-01-01"
LAST = "2024-12-31"


def download(url: str = SOURCE) -> bytes:
    """Fetch public research data without a credential or third-party mirror."""
    if url not in (SOURCE, FACTOR_SOURCE):
        raise ValueError("only originator HTTPS archives are supported")
    request = urllib.request.Request(
        url, headers={"User-Agent": "TradeHubResearch/0.3"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:  # nosec B310
        data = response.read(MAX_SIZE + 1)
    if len(data) > MAX_SIZE:
        raise ValueError("source archive too large")
    return data


def parse_archive(data: bytes, start: str = FIRST, end: str = LAST) -> pd.DataFrame:
    """Read the first explicitly value-weighted daily return block as decimal returns."""
    if len(data) > MAX_SIZE:
        raise ValueError("source archive too large")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [
            x
            for x in archive.infolist()
            if not x.is_dir() and x.filename.lower().endswith(".csv")
        ]
        if len(members) != 1 or members[0].file_size > MAX_SIZE:
            raise ValueError("unexpected CSV archive contents")
        body = archive.read(members[0]).decode("utf-8-sig")
    lines = body.splitlines()
    heading = next(
        (
            i
            for i, line in enumerate(lines)
            if "value weighted returns" in line.lower().replace("-", " ")
            and "daily" in line.lower()
        ),
        None,
    )
    if heading is None:
        # Some official versions omit 'daily' in the section label. The date
        # schema below independently rejects monthly/annual sections.
        heading = next(
            (
                i
                for i, line in enumerate(lines)
                if "value weighted returns" in line.lower().replace("-", " ")
            ),
            None,
        )
    if heading is None:
        raise ValueError("value-weighted return section not found")
    header_index = next(
        (
            i
            for i in range(heading + 1, min(heading + 8, len(lines)))
            if lines[i].lstrip().startswith(",")
        ),
        None,
    )
    if header_index is None:
        raise ValueError("industry header not found")
    header = [x.strip() for x in next(csv.reader([lines[header_index]]))]
    if (
        len(header) != 13
        or len(set(header[1:])) != 12
        or any(not x for x in header[1:])
    ):
        raise ValueError("expected twelve distinct industry columns")
    rows: list[list[str | float]] = []
    for line in lines[header_index + 1 :]:
        row = next(csv.reader([line]), [])
        if not row or not row[0].strip().isdigit() or len(row[0].strip()) != 8:
            if rows:
                break
            continue
        if len(row) != 13:
            raise ValueError("malformed daily return row")
        rows.append([row[0].strip(), *(float(x) for x in row[1:])])
    if not rows:
        raise ValueError("no daily value-weighted returns")
    returns = pd.DataFrame(rows, columns=["date", *header[1:]]).set_index("date")
    returns.index = pd.to_datetime(returns.index, format="%Y%m%d", errors="raise")
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("invalid daily return calendar")
    if returns.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7) or returns.index[
        -1
    ] < pd.Timestamp(end) - pd.Timedelta(days=7):
        raise ValueError("source does not cover requested period")
    returns = returns.loc[
        (returns.index >= pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))
    ].astype(float)
    if (
        returns.isin([-99.99, -999]).any().any()
        or not np.isfinite(returns.to_numpy()).all()
        or (returns <= -100).any().any()
        or returns.empty
    ):
        raise ValueError("missing or invalid returns in the predeclared period")
    return returns / 100


def parse_factors(data: bytes, start: str = FIRST, end: str = LAST) -> pd.DataFrame:
    """Read the originator's daily three-factor archive, percent to decimal."""
    if len(data) > MAX_SIZE:
        raise ValueError("factor archive too large")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [
            x
            for x in archive.infolist()
            if not x.is_dir() and x.filename.lower().endswith(".csv")
        ]
        if len(members) != 1 or members[0].file_size > MAX_SIZE:
            raise ValueError("invalid factor archive")
        lines = archive.read(members[0]).decode("utf-8-sig").splitlines()
    names = ["Mkt-RF", "SMB", "HML", "RF"]
    header = next(
        (
            i
            for i, line in enumerate(lines)
            if [x.strip() for x in next(csv.reader([line]), [])][1:] == names
        ),
        None,
    )
    if header is None:
        raise ValueError("factor header not found")
    rows: list[list[str | float]] = []
    for line in lines[header + 1 :]:
        row = next(csv.reader([line]), [])
        if not row or not row[0].strip().isdigit() or len(row[0].strip()) != 8:
            if rows:
                break
            continue
        if len(row) != 5:
            raise ValueError("invalid daily factor row")
        rows.append([row[0].strip(), *(float(x) for x in row[1:])])
    frame = pd.DataFrame(rows, columns=["date", *names]).set_index("date")
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d", errors="raise")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("invalid factor dates")
    if (
        frame.empty
        or frame.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7)
        or frame.index[-1] < pd.Timestamp(end) - pd.Timedelta(days=7)
    ):
        raise ValueError("factor source does not cover requested period")
    frame = frame.loc[
        (frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))
    ].astype(float)
    if (
        frame.empty
        or frame.isin([-99.99, -999]).any().any()
        or not np.isfinite(frame.to_numpy()).all()
    ):
        raise ValueError("missing or invalid factor observations")
    return frame / 100


def main() -> None:
    """Evaluate the separate industry portfolio protocol and optional factors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="locally acquired original archive"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument(
        "--factor-archive", type=Path, help="locally acquired original factor archive"
    )
    parser.add_argument(
        "--factors",
        action="store_true",
        help="include independent FF3/HAC performance diagnostics",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "output directory already exists; preserve prior research evidence"
        )
    data = args.archive.read_bytes() if args.archive else download()
    returns = parse_archive(data)
    prices = 100 * (1 + returns).cumprod()
    source = {
        "kind": "historical_industry_research_portfolios",
        "empirical": True,
        "url": SOURCE,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "accessed_at_utc": datetime.now(UTC).isoformat(),
        "source_range": [FIRST, LAST],
        "data_owner": "Eugene F. Fama and Kenneth R. French",
        "licence": "source copyright; raw archive not redistributed",
        "limitations": "revised daily value-weighted industry portfolios, not traded assets or stock-level FIP replication; hypothetical costs",
    }
    factor_data = (
        args.factor_archive.read_bytes()
        if args.factor_archive
        else download(FACTOR_SOURCE)
        if args.factors
        else None
    )
    factors = parse_factors(factor_data) if factor_data is not None else None
    if factors is not None and factor_data is not None:
        if not returns.index.equals(factors.index):
            raise ValueError(
                "industry and factor calendars differ; do not silently drop sessions"
            )
        source["factor_archive"] = {
            "url": FACTOR_SOURCE,
            "sha256": hashlib.sha256(factor_data).hexdigest(),
            "hac_lags": 5,
        }
    rows = run_suite(
        prices, args.output, source, include_walk_forward=args.walk_forward
    )
    if factors is not None:
        factor_plan = {
            "scope": "FF3/HAC diagnostics of completed fixed-panel accounts",
            "factor_archive_sha256": hashlib.sha256(factor_data).hexdigest()
            if factor_data
            else None,
            "lags": 5,
            "sessions": 252,
        }
        with experiment_record(args.output / "factor_analysis", factor_plan):
            diagnostics = []
            for row in rows:
                path = (
                    args.output
                    / str(row["phase"])
                    / f"cost_{cast(float, row['trade_bps']):g}bps"
                    / str(row["strategy"])
                    / "daily.csv"
                )
                daily = pd.read_csv(path, index_col="date", parse_dates=True)
                diagnostics.append(
                    {
                        "phase": row["phase"],
                        "strategy": row["strategy"],
                        "trade_bps": row["trade_bps"],
                        **factor_regression(daily["return"], factors.loc[daily.index]),
                    }
                )
            pd.DataFrame(diagnostics).to_csv(
                args.output / "factor_diagnostics.csv", index=False
            )
    print(
        f"Completed {len(rows)} historical industry-portfolio simulations (not stock-level)."
    )


if __name__ == "__main__":
    main()
