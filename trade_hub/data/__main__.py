"""Explicit, local-only provider ingestion command; credentials from environment."""

from __future__ import annotations

import argparse
import asyncio
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import cast

from .ingestion import (
    ENDPOINTS,
    Endpoint,
    Provider,
    Request,
    Snapshot,
    SnapshotStore,
    daily_bars,
)


def main() -> None:
    """Fetch observed vintages or export an explicitly dated local snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser(
        "fetch", help="fetch and atomically store provider snapshots"
    )
    fetch.add_argument("--db", type=Path, required=True)
    fetch.add_argument("--endpoint", choices=sorted(ENDPOINTS), required=True)
    fetch.add_argument("--symbols", nargs="+", default=[])
    fetch.add_argument("--state", choices=["active", "delisted"], default="active")
    fetch.add_argument("--requests-per-minute", type=float, default=5)
    fetch.add_argument("--concurrency", type=int, default=4)
    export = sub.add_parser(
        "export-daily",
        help="export dated raw and adjusted observations from a specific observed vintage",
    )
    export.add_argument("--db", type=Path, required=True)
    export.add_argument("--symbols", nargs="+", required=True)
    export.add_argument(
        "--as-of", required=True, help="ISO 8601 timestamp with timezone"
    )
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        endpoint = cast(Endpoint, args.endpoint)
        if endpoint == "LISTING_STATUS":
            if args.symbols:
                parser.error("listing status does not accept symbols")
            requests = [Request(endpoint, state=args.state)]
        else:
            if not args.symbols or args.state != "active":
                parser.error(
                    "non-listing endpoint requires symbols and no listing state"
                )
            requests = [Request(endpoint, symbol) for symbol in args.symbols]

        async def retrieve() -> list[Snapshot]:
            p = Provider.from_env(
                requests_per_minute=args.requests_per_minute,
                concurrency=args.concurrency,
            )
            return await p.fetch_many(requests)

        snapshots = asyncio.run(retrieve())
        count = SnapshotStore(args.db).write(snapshots)
        print(f"Committed {count} observed vintages to local SQLite store.")
    else:
        if not args.db.is_file():
            parser.error("database must already exist")
        cutoff = datetime.fromisoformat(args.as_of)
        store = SnapshotStore(args.db, read_only=True)
        rows = []
        for symbol in dict.fromkeys(args.symbols):
            snapshot = store.as_of(
                Request("TIME_SERIES_DAILY_ADJUSTED", symbol), cutoff
            )
            if snapshot is None:
                raise ValueError(f"no observed daily vintage by cutoff for {symbol}")
            for bar in daily_bars(snapshot):
                rows.append(
                    {
                        "symbol": symbol,
                        **asdict(bar),
                        "observed_at": snapshot.observed_at.isoformat(),
                        "payload_sha256": snapshot.digest,
                    }
                )
        with args.output.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"Exported {len(rows)} rows; historical availability is not inferred from retrieval time."
        )


if __name__ == "__main__":
    main()
