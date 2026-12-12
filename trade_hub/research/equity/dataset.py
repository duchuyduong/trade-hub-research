"""Calibration-only legacy-track selection and strict research panel assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from trade_hub.data.corporate_actions import reconstruct_track
from trade_hub.data.recovery import digest_file
from trade_hub.data.recovery_audit import local_connection, session_calendar
from trade_hub.research.engine import validate_prices
from trade_hub.research.market import MarketTape
from trade_hub.research.provenance import experiment_record


class DataBlocked(ValueError):
    """Required observations/identity/events unavailable; never fix by selecting survivors."""


def freeze_cohort(audit: Path, output: Path, *, holdings: int = 20) -> list[str]:
    """Select only on the final 252 exchange sessions of 2004; no future predicate."""
    if type(holdings) is not int or holdings < 1:
        raise ValueError("positive integer cohort size required")
    if json.loads((audit / "manifest.json").read_text())["status"] != "complete":
        raise DataBlocked("full source audit must finish before cohort selection")
    plan = {
        "scope": "pre-2005 selection conditional on uncertified legacy symbol database",
        "canonical_sha256": digest_file(audit / "canonical-daily.parquet"),
        "audit_sha256": digest_file(audit / "audit.json"),
        "holdings": holdings,
        "selection_cutoff": "2004-12-31",
        "algorithm": "mean raw close*raw volume over final 252 XNYS sessions; complete valid calibration observations; descending, symbol tie-break",
    }
    with experiment_record(output, plan):
        connection = local_connection(output)
        try:
            calendar = session_calendar("2000-01-01", "2004-12-31").iloc[-252:]
            connection.register("calibration", calendar)
            connection.read_parquet(str(audit / "canonical-daily.parquet")).create_view(
                "bars"
            )
            ranking = connection.execute(
                "SELECT symbol,avg(CAST(close AS DOUBLE)*CAST(volume AS DOUBLE)) AS mean_dollar_volume,count(*) AS sessions FROM bars JOIN calibration ON bars.fiscal_date_ending=calibration.date GROUP BY symbol HAVING count(*)=252 AND count(distinct fiscal_date_ending)=252 ORDER BY mean_dollar_volume DESC,symbol"
            ).fetchdf()
            if len(ranking) < holdings:
                raise DataBlocked("insufficient calibration-only eligible tracks")
            ranking.to_parquet(output / "ranking.parquet", index=False)
            selected = ranking.symbol.iloc[:holdings].tolist()
            (output / "cohort.json").write_text(
                json.dumps(
                    {
                        "symbols": selected,
                        "eligible_tracks": len(ranking),
                        "source_conditioned": True,
                        "verified_stable_ids": False,
                        "future_availability_used": False,
                    },
                    indent=2,
                )
                + "\n"
            )
            return selected
        finally:
            connection.close()


def build_panel(
    audit: Path,
    cohort: Path,
    output: Path,
    *,
    first: str = "2003-01-01",
    last: str = "2024-10-25",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reject incomplete selected tracks; never shrink a cohort using holdout coverage."""
    selected = json.loads((cohort / "cohort.json").read_text())["symbols"]
    calendar_frame = session_calendar(first, last)
    calendar = pd.DatetimeIndex(calendar_frame.date)
    plan = {
        "scope": "strict fixed cohort; no imputed gaps or verified security-master claim",
        "cohort_sha256": digest_file(cohort / "cohort.json"),
        "source_sha256": digest_file(audit / "canonical-daily.parquet"),
        "calendar_first": first,
        "calendar_last": last,
        "symbols": selected,
    }
    with experiment_record(output, plan):
        connection = local_connection(output)
        try:
            connection.read_parquet(str(audit / "canonical-daily.parquet")).create_view(
                "bars"
            )
            prices = pd.DataFrame(index=calendar)
            volume = pd.DataFrame(index=calendar)
            blocked = []
            for symbol in selected:
                rows = connection.execute(
                    "SELECT * FROM bars WHERE symbol=? AND fiscal_date_ending BETWEEN ? AND ? ORDER BY fiscal_date_ending",
                    (symbol, first, last),
                ).fetchdf()
                dates = pd.DatetimeIndex(rows.fiscal_date_ending)
                missing = calendar.difference(dates)
                extra = dates.difference(calendar)
                if len(missing) or len(extra) or not dates.is_unique:
                    blocked.append(
                        {
                            "symbol": symbol,
                            "missing_sessions": len(missing),
                            "off_calendar": len(extra),
                            "missing_dates": [str(d.date()) for d in missing],
                        }
                    )
                    continue
                track = reconstruct_track(rows, calendar)
                track.to_parquet(
                    output / (hashlib.sha256(symbol.encode()).hexdigest() + ".parquet")
                )
                prices[symbol] = track.total_return_index
                volume[symbol] = rows.set_index("fiscal_date_ending").close.astype(
                    float
                ) * rows.set_index("fiscal_date_ending").volume.astype(float)
            (output / "blocked.json").write_text(json.dumps(blocked, indent=2) + "\n")
            if blocked:
                raise DataBlocked(
                    "selected cohort has unknown/rejected observations; see blocked.json; no names removed"
                )
            prices = validate_prices(prices)
            volume = volume.reindex(columns=prices.columns)
            prices.to_parquet(output / "total_return_panel.parquet")
            volume.to_parquet(output / "raw_dollar_volume.parquet")
            return prices, volume
        finally:
            connection.close()


def observed_cohort_tape(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    hypothetical_borrow: bool = False,
    states: pd.DataFrame | None = None,
) -> MarketTape:
    """Adapt complete observed marks to an explicitly limited lifecycle scenario.

    An active state means an observed positive daily bar, not certification of
    listing status, intraday tradability or a stable issuer ID. No missing bar is
    inferred to be an IPO/halt/delist. Shorts require an explicit hypothetical
    borrow assumption; no real locate history is claimed.
    """
    p = validate_prices(prices)
    v = volume.reindex(index=p.index, columns=p.columns)
    if not np.isfinite(v.to_numpy()).all() or (v < 0).any().any():
        raise DataBlocked("complete observed raw dollar volume required")
    if states is None:
        states = pd.DataFrame("active", index=p.index, columns=p.columns)
    tape = MarketTape(
        p,
        v,
        states,
        states.eq("active"),
        pd.DataFrame(hypothetical_borrow, index=p.index, columns=p.columns),
        pd.DataFrame(np.nan, index=p.index, columns=p.columns),
    )
    tape.validate()
    return tape


def build_reference_baskets(audit: Path, references: Path, output: Path) -> None:
    """Frozen six-name action-verification basket; never a replacement universe."""
    from .references import REFERENCE_SYMBOLS, parse_yahoo

    calendar = pd.DatetimeIndex(session_calendar("2010-07-01", "2024-10-25").date)
    plan = {
        "scope": "predeclared exploratory source/reference vendor sensitivity basket",
        "canonical_sha256": digest_file(audit / "canonical-daily.parquet"),
        "reference_hashes": {
            symbol: digest_file(references / f"{symbol}.json")
            for symbol in REFERENCE_SYMBOLS
        },
        "amendment": "docs/historical-equity-amendment.md",
        "symbols": list(REFERENCE_SYMBOLS),
    }
    with experiment_record(output, plan):
        connection = local_connection(output)
        source_panel = pd.DataFrame(index=calendar)
        reference_panel = pd.DataFrame(index=calendar)
        volumes = pd.DataFrame(index=calendar)
        try:
            connection.read_parquet(str(audit / "canonical-daily.parquet")).create_view(
                "bars"
            )
            for symbol in REFERENCE_SYMBOLS:
                raw = connection.execute(
                    "SELECT * FROM bars WHERE symbol=? AND fiscal_date_ending BETWEEN ? AND ? ORDER BY fiscal_date_ending",
                    (symbol, str(calendar[0].date()), str(calendar[-1].date())),
                ).fetchdf()
                if (
                    not pd.DatetimeIndex(raw.fiscal_date_ending)
                    .as_unit("ns")
                    .equals(calendar.as_unit("ns"))
                ):
                    raise DataBlocked(
                        "frozen reference basket has missing source observations"
                    )
                source_panel[symbol] = reconstruct_track(
                    raw, calendar
                ).total_return_index
                reference = parse_yahoo(references / f"{symbol}.json", symbol).reindex(
                    calendar
                )
                if (
                    reference[["reference_close", "reference_dividend"]]
                    .isna()
                    .any()
                    .any()
                    or (reference.reference_close <= 0).any()
                ):
                    raise DataBlocked(
                        "frozen reference basket has missing/invalid reference observations"
                    )
                gross = (
                    reference.reference_close + reference.reference_dividend
                ) / reference.reference_close.shift(1)
                gross.iloc[0] = 1.0  # initial wealth, not an inferred pre-entry return
                reference_panel[symbol] = 100 * gross.cumprod()
                volumes[symbol] = raw.set_index("fiscal_date_ending").close.astype(
                    float
                ) * raw.set_index("fiscal_date_ending").volume.astype(float)
            for name, panel in (
                ("source", source_panel),
                ("reference", reference_panel),
            ):
                directory = output / name
                directory.mkdir()
                validate_prices(panel).to_parquet(
                    directory / "total_return_panel.parquet"
                )
                volumes.reindex(columns=sorted(volumes.columns)).to_parquet(
                    directory / "raw_dollar_volume.parquet"
                )
        finally:
            connection.close()


def main() -> None:
    """Select the frozen cohort or construct the requested complete panels."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cohort", "panel", "references"])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    if args.stage == "cohort":
        freeze_cohort(args.audit, args.output)
    elif args.stage == "panel":
        if args.cohort is None:
            parser.error("panel stage requires --cohort")
        build_panel(args.audit, args.cohort, args.output)
    else:
        if args.references is None:
            parser.error("references stage requires --references")
        build_reference_baskets(args.audit, args.references, args.output)


if __name__ == "__main__":
    main()
