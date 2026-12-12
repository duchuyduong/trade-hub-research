"""Run dynamic-universe experiments with explicit market states and dated filings."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields, replace
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import source_hash, strategies, synthetic_prices
from .engine import Strategy, metrics
from .fundamentals import Filing, FilingBook, accrual_signal
from .market import Execution, MarketTape, Signal, price_signal, simulate
from .provenance import experiment_record

TAPE_COLUMNS = [
    "date",
    "security_id",
    "state",
    "adjusted_close",
    "dollar_volume",
    "member",
    "borrow",
    "delist_return",
]


def read_tape(path: Path, calendar: Path) -> MarketTape:
    """Require a complete explicit state matrix on the supplied exchange calendar."""
    raw = pd.read_csv(
        path, dtype={"security_id": str, "state": str, "member": str, "borrow": str}
    )
    if list(raw.columns) != TAPE_COLUMNS or raw["security_id"].isna().any():
        raise ValueError("invalid market tape columns or security IDs")
    raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="raise")
    cal = pd.read_csv(calendar)
    if list(cal.columns) != ["date"]:
        raise ValueError("calendar requires one date column")
    dates = pd.DatetimeIndex(
        pd.to_datetime(cal["date"], format="%Y-%m-%d", errors="raise")
    )
    if raw.duplicated(["date", "security_id"]).any():
        raise ValueError("duplicate security/session observation")
    for flag in ("member", "borrow"):
        if not raw[flag].isin(["true", "false"]).all():
            raise ValueError("boolean flags must be true or false")
        raw[flag] = raw[flag] == "true"

    def panel(column: str) -> pd.DataFrame:
        return (
            raw.pivot(index="date", columns="security_id", values=column)
            .sort_index(axis=1)
            .sort_index()
        )

    state = panel("state")
    if not state.index.equals(dates) or state.isna().any().any():
        raise ValueError(
            "market state required for every security and calendar session"
        )
    tape = MarketTape(
        panel("adjusted_close"),
        panel("dollar_volume"),
        state,
        panel("member"),
        panel("borrow"),
        panel("delist_return"),
    )
    tape.validate()
    return tape


def read_filings(path: Path) -> FilingBook:
    """Import exactly normalised filing records with verified publication times."""
    raw = pd.read_csv(path, dtype={"security_id": str})
    if list(raw.columns) != [f.name for f in fields(Filing)] or raw.isna().any().any():
        raise ValueError(
            "filings require the exact Filing schema and no missing fields"
        )
    filings = []
    for record in raw.to_dict(orient="records"):
        row = {str(key): value for key, value in record.items()}
        row["fiscal_end"] = date.fromisoformat(row["fiscal_end"])
        row["available_at"] = datetime.fromisoformat(row["available_at"])
        filings.append(Filing(**row))
    return FilingBook(filings)


def synthetic_market(seed: int = 42) -> tuple[MarketTape, FilingBook]:
    """Deterministic artificial universe with IPOs, halt, delisting and filing revisions."""
    p = synthetic_prices(seed)
    vol = pd.DataFrame(5e6, index=p.index, columns=p.columns)
    s = pd.DataFrame("active", index=p.index, columns=p.columns)
    s.iloc[:320, 11] = "not_listed"
    s.iloc[380:386, 2] = "halted"
    s.iloc[530, 3] = "delisted"
    s.iloc[531:, 3] = "retired"
    active = s == "active"
    member = s.isin(["active", "halted"])
    member.iloc[580:640, 5] = False
    borrow = active.copy()
    borrow.iloc[440:470, 0] = False
    pay = pd.DataFrame(np.nan, index=p.index, columns=p.columns)
    pay.iloc[530, 3] = -0.6
    tape = MarketTape(p.where(active), vol.where(active), s, member, borrow, pay)
    filings = []
    for year in range(2016, 2022):
        for i, symbol in enumerate(p.columns):
            values = dict(
                total_assets=100.0,
                total_liabilities=50.0,
                current_assets=45 + (i + year) % 12,
                current_liabilities=25.0,
                cash_and_short_investments=10.0 + i * 0.2,
                current_debt=5.0,
                tax_payable=2.0,
                total_debt=20.0 + i * 0.3,
                depreciation=3.0,
            )
            filing = Filing(
                symbol,
                date(year, 12, 31),
                datetime(year + 1, 3, 1, tzinfo=UTC),
                **values,
            )
            filings.append(filing)
            if i == 2 and year == 2018:
                filings.append(
                    replace(
                        filing,
                        available_at=datetime(2019, 7, 1, tzinfo=UTC),
                        current_assets=62,
                    )
                )
    return tape, FilingBook(filings)


def run_market_suite(
    tape: MarketTape, book: FilingBook | None, output: Path, source: dict[str, object]
) -> list[dict[str, object]]:
    """Predeclared price and optional filing strategies under three capacity/cost scenarios."""
    tape.validate()
    scenarios = {
        "low_cost": Execution(
            trade_bps=0, impact_bps=0, borrow_bps=0, participation=0.10
        ),
        "base": Execution(),
        "stress": Execution(
            trade_bps=20, impact_bps=100, borrow_bps=500, participation=0.005
        ),
    }
    specs: list[tuple[str, Strategy, Signal, int | None]] = [
        (spec.kind, spec, price_signal, None) for spec in strategies()
    ]
    if book is not None:
        for kind in ("sta", "snoa"):
            specs.append(
                (
                    kind,
                    Strategy("momentum", lookback=2, skip=0, rebalance=21),
                    accrual_signal(book, kind),
                    1,
                )
            )
    warmup = max(spec.lookback + spec.skip + 1 for spec in strategies())
    split = warmup + int((len(tape.close) - warmup) * 0.7)
    if not warmup + 20 <= split <= len(tape.close) - 20:
        raise ValueError("require 20 sessions per evaluation segment after warmup")
    hashes = {
        field.name: hashlib.sha256(
            getattr(tape, field.name).to_csv().encode()
        ).hexdigest()
        for field in fields(MarketTape)
    }
    manifest = {
        "source": source,
        "research_source_sha256": source_hash(),
        "panel_hashes": hashes,
        "filings_sha256": book.digest() if book is not None else None,
        "sessions": len(tape.close),
        "security_ids": list(tape.close.columns),
        "periods": {
            "development": [
                str(tape.close.index[warmup]),
                str(tape.close.index[split - 1]),
            ],
            "holdout": [str(tape.close.index[split]), str(tape.close.index[-1])],
        },
        "scenarios": {name: asdict(ex) for name, ex in scenarios.items()},
        "strategies": [
            {"name": label, **asdict(spec), "history_required": required}
            for label, spec, _, required in specs
        ],
        "limitations": "fractional adjusted-close simulation; explicit states from supplied data; no actual locate, fill or price guarantees",
    }
    with experiment_record(output, manifest):
        rows: list[dict[str, object]] = []
        for phase, start, end in (
            ("development", warmup, split),
            ("holdout", split, len(tape.close)),
        ):
            for scenario, execution in scenarios.items():
                for label, spec, signal, required in specs:
                    result = simulate(
                        tape,
                        spec,
                        execution,
                        start=start,
                        end=end,
                        signal=signal,
                        history_required=required,
                    )
                    directory = output / phase / scenario / label
                    directory.mkdir(parents=True)
                    for filename, frame in (
                        ("daily", result.daily),
                        ("weights", result.weights),
                        ("trades", result.trades),
                    ):
                        frame.to_csv(directory / f"{filename}.csv", index_label="date")
                    rows.append(
                        {
                            "phase": phase,
                            "scenario": scenario,
                            "strategy": label,
                            **metrics(result, execution.sessions),
                            "max_stale_gross": float(result.daily.stale_gross.max()),
                            "max_unlocated_short_gross": float(
                                result.daily.unlocated_short_gross.max()
                            ),
                            "max_gross_cap_breach": float(
                                result.daily.gross_cap_breach.max()
                            ),
                            "total_unfilled_notional": float(
                                result.daily.unfilled_notional.sum()
                            ),
                        }
                    )
        pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    return rows


def main() -> None:
    """Run capacity scenarios on a supplied or artificial security tape."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--synthetic", action="store_true")
    inputs.add_argument("--tape", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--filings", type=Path)
    parser.add_argument(
        "--metadata",
        type=Path,
        help="source provenance, price conventions, calendar and data rights",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    book: FilingBook | None
    if args.synthetic:
        if any((args.calendar, args.filings, args.metadata)):
            parser.error("synthetic fixture cannot be mixed with external data")
        tape, book = synthetic_market(args.seed)
        source = {"kind": "synthetic", "seed": args.seed, "empirical": False}
    else:
        if not args.calendar or not args.metadata:
            parser.error(
                "external tape requires an explicit calendar and metadata JSON"
            )
        metadata = json.loads(args.metadata.read_text())
        required = {
            "provider",
            "retrieved_at",
            "price_convention",
            "security_id_source",
            "calendar_source",
            "data_rights",
        }
        if (
            not isinstance(metadata, dict)
            or not required.issubset(metadata)
            or not all(metadata[key] for key in required)
        ):
            parser.error("incomplete data provenance metadata")
        tape = read_tape(args.tape, args.calendar)
        book = read_filings(args.filings) if args.filings else None
        source = {
            "kind": "user_supplied_dynamic_tape",
            "provenance": metadata,
            "independently_verified": False,
            "input_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (args.tape, args.calendar, args.metadata, args.filings)
                if path
            },
        }
    rows = run_market_suite(tape, book, args.output, source)
    print(f"Completed {len(rows)} dynamic-universe simulations.")


if __name__ == "__main__":
    main()
