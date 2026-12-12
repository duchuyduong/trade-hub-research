"""Independent revised-price/action validation; references are not historical vintages."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade_hub.data.corporate_actions import reconstruct_track
from trade_hub.data.recovery import digest_file
from trade_hub.data.recovery_audit import (
    local_connection,
    session_calendar,
)
from trade_hub.research.provenance import experiment_record

REFERENCE_SYMBOLS = ("AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "IBM")


def parse_yahoo(path: Path, symbol: str) -> pd.DataFrame:
    """Parse split-adjusted quote closes, independently adjusted closes and ex-date cash."""
    data = json.loads(path.read_text())["chart"]
    if data.get("error") or len(data["result"]) != 1:
        raise ValueError("invalid chart response")
    result = data["result"][0]
    if result["meta"]["symbol"] != symbol:
        raise ValueError("reference identity mismatch")
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    frame = pd.DataFrame(
        {
            "reference_close": result["indicators"]["quote"][0]["close"],
            "reference_adjusted_close": result["indicators"]["adjclose"][0]["adjclose"],
        },
        index=dates,
    )
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("invalid reference sessions")
    cash = {
        pd.Timestamp(value["date"], unit="s", tz="UTC")
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None): float(value["amount"])
        for value in result.get("events", {}).get("dividends", {}).values()
    }
    splits = {
        pd.Timestamp(value["date"], unit="s", tz="UTC")
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None): float(value["numerator"]) / float(value["denominator"])
        for value in result.get("events", {}).get("splits", {}).values()
    }
    # Absent dividend/split *events* mean no reported action, not an imputed price.
    frame["reference_dividend"] = [cash.get(d, 0) for d in dates]
    frame["reference_split"] = 1.0
    frame["reference_split_mapped_from_closed_date"] = False
    for effective_date, ratio in splits.items():
        position = int(dates.searchsorted(effective_date))
        if position < len(dates):
            session = dates[position]
            if session != effective_date:
                expected = session_calendar(
                    str(effective_date.date()), str(session.date())
                )
                if effective_date.date() in set(expected.date):
                    raise ValueError(
                        "reference action session is missing on an open exchange date"
                    )
            frame.loc[session, "reference_split"] *= ratio
            frame.loc[session, "reference_split_mapped_from_closed_date"] = (
                session != effective_date
            )

    if (
        not np.isfinite(frame.reference_dividend).all()
        or (frame.reference_dividend < 0).any()
        or not np.isfinite(frame.reference_split).all()
        or (frame.reference_split <= 0).any()
    ):
        raise ValueError("invalid reference corporate actions")

    return frame


def compare_track(
    raw: pd.DataFrame, reference: pd.DataFrame, calendar: pd.DatetimeIndex
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare like-for-like forward reinvestment and separately disclose back adjustment.

    Yahoo quote closes and dividends are already adjusted to a common split basis.
    Its backward-adjusted close convention can differ from reinvestment at the
    ex-date close; that difference is measured, never silently erased.
    """
    reconstructed = reconstruct_track(raw, calendar)
    reference = reference.reindex(reconstructed.index)
    combined = reconstructed.join(reference)
    ref_gross = (
        combined.reference_close + combined.reference_dividend
    ) / combined.reference_close.shift(1)
    combined["reference_forward_gross"] = ref_gross.where(
        combined.session_distance == 1
    )
    combined["reference_adjusted_gross"] = (
        combined.reference_adjusted_close / combined.reference_adjusted_close.shift(1)
    )
    combined["forward_error"] = (
        combined.total_gross_return - combined.reference_forward_gross
    )
    combined["adjusted_close_convention_difference"] = (
        combined.total_gross_return - combined.reference_adjusted_gross
    )
    errors = combined.forward_error.dropna().abs()
    split_error = (
        combined.split_coefficient.astype(float) / combined.reference_split - 1
    ).abs()
    reference_prices = combined[["reference_close", "reference_adjusted_close"]]
    missing = (~np.isfinite(reference_prices) | (reference_prices <= 0)).any(axis=1)
    return combined, {
        "matched_returns": len(errors),
        "missing_reference_sessions": int(missing.sum()),
        "median_absolute_forward_error": float(errors.median())
        if len(errors)
        else None,
        "max_absolute_forward_error": float(errors.max()) if len(errors) else None,
        "daily_differences_above_5bps": int((errors > 0.0005).sum()),
        "action_ratio_mismatches_above_1bp": int((split_error > 0.0001).sum()),
        "max_adjusted_close_convention_difference": float(
            combined.adjusted_close_convention_difference.abs().max()
        ),
        "source_dividend_events": int(
            (combined.dividend_amount.astype(float) != 0).sum()
        ),
        "source_split_events": int(
            (combined.split_coefficient.astype(float) != 1).sum()
        ),
        "reference_status": "independent revised-source comparison, not proof of complete distributions or stable identity",
    }


def validate_references(
    snapshot: Path,
    references: Path,
    output: Path,
    *,
    symbols: tuple[str, ...] = REFERENCE_SYMBOLS,
) -> None:
    """Compare specified legacy tracks with revised references and record failures."""
    if (
        not symbols
        or len(set(symbols)) != len(symbols)
        or any(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.^=-]{0,29}", symbol) is None
            for symbol in symbols
        )
    ):
        raise ValueError("unique safe reference symbols required")
    if json.loads((snapshot / "manifest.json").read_text()).get("status") != "complete":
        raise ValueError("complete source snapshot required")
    plan = {
        "scope": "independent current-vintage raw/action/adjusted-reference validation",
        "symbols": list(symbols),
        "source_manifest_sha256": digest_file(snapshot / "manifest.json"),
        "reference_hashes": {
            symbol: digest_file(references / f"{symbol}.json") for symbol in symbols
        },
    }
    with experiment_record(output, plan):
        connection = local_connection(output)
        try:
            connection.read_parquet(
                str(snapshot / "DailyAdjustedData" / "*.parquet")
            ).create_view("raw")
            reports = []
            for symbol in symbols:
                frame = connection.execute(
                    "SELECT * FROM raw WHERE symbol=? ORDER BY fiscal_date_ending,DailyAdjustedID",
                    (symbol,),
                ).fetchdf()
                value_columns = [c for c in frame if c != "DailyAdjustedID"]
                unique = frame.drop_duplicates(value_columns)
                conflicts = unique.duplicated(
                    ["symbol", "fiscal_date_ending"], keep=False
                )
                if conflicts.any():
                    unique.loc[conflicts].to_parquet(
                        output / f"{symbol}-conflicts.parquet", index=False
                    )
                    reports.append(
                        {
                            "symbol": symbol,
                            "status": "blocked",
                            "conflicting_rows": int(conflicts.sum()),
                        }
                    )
                    continue
                # Validation preserves all raw values in the underlying export.
                if not len(unique):
                    raise ValueError("reference symbol absent from source")
                calendar_frame = session_calendar(
                    str(unique.fiscal_date_ending.min().date()),
                    str(unique.fiscal_date_ending.max().date()),
                )
                calendar = pd.DatetimeIndex(calendar_frame.date)
                compared, report = compare_track(
                    unique, parse_yahoo(references / f"{symbol}.json", symbol), calendar
                )
                compared.to_parquet(output / f"{symbol}-comparison.parquet")
                reports.append({"symbol": symbol, "status": "compared", **report})
            (output / "validation.json").write_text(
                json.dumps(reports, indent=2, allow_nan=False) + "\n"
            )
        finally:
            connection.close()


def main() -> None:
    """Validate actions and prices from retained source and reference files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_references(args.snapshot, args.references, args.output)


if __name__ == "__main__":
    main()
