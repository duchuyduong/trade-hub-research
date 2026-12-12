"""Restartable observation schedules and explicit-calendar research exports."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

from .ingestion import Request, Snapshot, SnapshotStore, daily_bars


class Source(Protocol):
    """Adapters supply validated, observation-stamped snapshots in request order."""

    async def fetch_many(self, requests: list[Request]) -> list[Snapshot]: ...


async def acquire(
    source: Source,
    store: SnapshotStore,
    requests: list[Request],
    due: datetime,
    *,
    batch_size: int = 16,
) -> int:
    """Acquire only requests without a vintage since this scheduled UTC instant.

    Each committed chunk is its own restart checkpoint. Never date a response
    at its intended schedule time. Use a separate database per provider.
    """
    if due.utcoffset() is None or due > datetime.now(UTC) or batch_size < 1:
        raise ValueError("require an elapsed aware schedule and positive batch size")
    now = datetime.now(UTC)
    pending = [
        r
        for r in dict.fromkeys(requests)
        if (old := store.as_of(r, now)) is None or old.observed_at < due
    ]
    count = 0
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        items = await source.fetch_many(chunk)
        if [s.request for s in items] != chunk or any(
            not due <= s.observed_at <= datetime.now(UTC) for s in items
        ):
            raise ValueError("incomplete, stale or mismatched batch")
        count += store.write(items)
        logging.getLogger(__name__).info(
            "batch committed",
            extra={"written": count, "pending": len(pending) - start - len(items)},
        )
    return count


async def schedule(
    source: Source,
    store: SnapshotStore,
    requests: list[Request],
    instants: list[datetime],
) -> None:
    """Wait for explicit instants, propagating cancellation and provider failures."""
    if any(t.utcoffset() is None for t in instants) or instants != sorted(
        set(instants)
    ):
        raise ValueError("require unique chronological timestamps")
    for t in instants:
        await asyncio.sleep(max(0, (t - datetime.now(UTC)).total_seconds()))
        await acquire(source, store, requests, t)


def export_sessions(
    store: SnapshotStore,
    request: Request,
    cutoff: datetime,
    sessions: list[date],
    output: Path,
) -> list[date]:
    """Write available daily rows and a gap receipt. Never impute missing sessions."""
    if (
        not sessions
        or sessions != sorted(set(sessions))
        or sessions[-1] > cutoff.date()
    ):
        raise ValueError("invalid session calendar")
    snapshot = store.as_of(request, cutoff)
    if snapshot is None:
        raise ValueError("no vintage available")
    bars = daily_bars(snapshot)
    rows = {b.session: b for b in bars}
    if len(rows) != len(bars):
        raise ValueError("duplicate daily bars")
    missing = [d for d in sessions if d not in rows]
    output.mkdir(parents=True, exist_ok=False)
    path = output / "bars.parquet"
    # An all-missing calendar still has the same typed, zero-row schema.
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("session", pa.date32()),
            ("open", pa.float64()),
            ("high", pa.float64()),
            ("low", pa.float64()),
            ("close", pa.float64()),
            ("adjusted_close", pa.float64()),
            ("volume", pa.int64()),
            ("dividend", pa.float64()),
            ("split", pa.float64()),
        ]
    )
    table = pa.Table.from_pylist(
        [asdict(rows[d]) for d in sessions if d in rows], schema=schema
    )
    pq.write_table(table, path)
    record = dict(
        request=request.identity,
        observed=snapshot.observed_at.isoformat(),
        cutoff=cutoff.isoformat(),
        source_sha256=snapshot.digest,
        calendar=list(map(str, sessions)),
        missing=list(map(str, missing)),
        parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (output / "manifest.json").write_text(json.dumps(record, sort_keys=True))
    return missing
