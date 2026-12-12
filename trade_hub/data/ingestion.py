"""Bounded asynchronous ingestion; immutable raw response vintages.

Provider credentials are injected, never logged. Store publication and observation
metadata separately: retrieval time is not historical filing availability.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import math
import os
import secrets
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import aiohttp

Endpoint = Literal[
    "OVERVIEW",
    "TIME_SERIES_DAILY_ADJUSTED",
    "TIME_SERIES_MONTHLY_ADJUSTED",
    "INCOME_STATEMENT",
    "BALANCE_SHEET",
    "CASH_FLOW",
    "LISTING_STATUS",
]
ENDPOINTS = frozenset(
    {
        "OVERVIEW",
        "TIME_SERIES_DAILY_ADJUSTED",
        "TIME_SERIES_MONTHLY_ADJUSTED",
        "INCOME_STATEMENT",
        "BALANCE_SHEET",
        "CASH_FLOW",
        "LISTING_STATUS",
    }
)
BASE_URL = "https://www.alphavantage.co/query"
MAX_BYTES = 32 * 1024 * 1024


class ProviderError(RuntimeError):
    """Sanitised provider failure; never includes the credential or URL."""


class RetryableError(ProviderError):
    """A transient transport or rate-limit failure."""


@dataclass(frozen=True, slots=True)
class Request:
    """One endpoint request; listing queries use an explicit active/delisted state."""

    endpoint: Endpoint
    symbol: str = ""
    state: Literal["active", "delisted"] = "active"

    def __post_init__(self) -> None:
        if self.endpoint not in ENDPOINTS:
            raise ValueError("unsupported provider endpoint")
        if self.endpoint == "LISTING_STATUS":
            if self.symbol or self.state not in ("active", "delisted"):
                raise ValueError("listing request requires state, not symbol")
        elif (
            not self.symbol
            or self.symbol != self.symbol.strip()
            or self.state != "active"
        ):
            raise ValueError("non-listing request requires a symbol")

    @property
    def identity(self) -> str:
        """Stable endpoint-specific request identifier; never includes a secret."""
        return f"{self.endpoint}:{self.state if self.endpoint == 'LISTING_STATUS' else self.symbol}"

    def parameters(self) -> dict[str, str]:
        """Return endpoint arguments without credentials for transport assembly."""
        params: dict[str, str] = {"function": self.endpoint}
        if self.endpoint == "LISTING_STATUS":
            params["state"] = self.state
        else:
            params["symbol"] = self.symbol
        if self.endpoint == "TIME_SERIES_DAILY_ADJUSTED":
            params["outputsize"] = "full"
        return params


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A provider response exactly as retrieved, with UTC observation timestamp."""

    request: Request
    observed_at: datetime
    payload: bytes

    def __post_init__(self) -> None:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("observation timestamp must be timezone aware")
        if not self.payload or len(self.payload) > MAX_BYTES:
            raise ValueError("invalid snapshot size")
        validate_payload(self.request, self.payload)

    @property
    def digest(self) -> str:
        """Return the SHA-256 hex digest of the original response bytes."""
        return hashlib.sha256(self.payload).hexdigest()


Transport = Callable[[dict[str, str], float], Awaitable[bytes]]


async def default_transport(parameters: dict[str, str], timeout: float) -> bytes:
    """Cancellable native async HTTPS; no redirect or detached blocking request.

    Each request owns its session so cancellation closes its resources before
    a retry releases/reacquires the Provider semaphore. At the conservative
    acquisition rate, avoiding cross-loop session ownership is more valuable
    than keeping a connection pool alive between calls.
    """
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout),
            headers={"User-Agent": "TradeHubResearch/0.3"},
            trust_env=False,
        ) as session:
            async with session.get(
                BASE_URL, params=parameters, allow_redirects=False
            ) as response:
                status = response.status
                if 300 <= status < 400:
                    raise ProviderError("provider redirect refused")
                if status == 429 or 500 <= status < 600:
                    raise RetryableError(f"provider HTTP {status}")
                if status != 200:
                    raise ProviderError(f"provider HTTP {status}")
                body = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise ProviderError("provider response exceeds size limit")
                return bytes(body)
    except (aiohttp.ClientError, TimeoutError):
        raise RetryableError("provider transport unavailable") from None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate dates or fields before JSON decoding can discard evidence."""
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate response field")
    return values


def validate_payload(request: Request, payload: bytes) -> None:
    """Reject provider error bodies, malformed responses and empty datasets."""
    try:
        decoded = payload.decode("utf-8-sig")
        if decoded.lstrip().startswith("{"):
            data: Any = json.loads(decoded, object_pairs_hook=_unique_object)
            if not isinstance(data, dict):
                raise ValueError
            if "Note" in data:
                raise RetryableError("provider rate limit")
            if "Information" in data or "Error Message" in data:
                raise ProviderError(
                    "provider rejected request or entitlement unavailable"
                )
            if request.endpoint == "LISTING_STATUS":
                raise ValueError
            keys = {
                "OVERVIEW": "Symbol",
                "TIME_SERIES_DAILY_ADJUSTED": "Time Series (Daily)",
                "TIME_SERIES_MONTHLY_ADJUSTED": "Monthly Adjusted Time Series",
                "INCOME_STATEMENT": "annualReports",
                "BALANCE_SHEET": "annualReports",
                "CASH_FLOW": "annualReports",
            }
            if not data.get(keys[request.endpoint]):
                raise ValueError
            if request.endpoint == "OVERVIEW" and data["Symbol"] != request.symbol:
                raise ValueError
            if "symbol" in data and data["symbol"] != request.symbol:
                raise ValueError
            metadata = data.get("Meta Data", {})
            if (
                not isinstance(metadata, dict)
                or metadata.get("2. Symbol", request.symbol) != request.symbol
            ):
                raise ValueError
            if request.endpoint == "TIME_SERIES_DAILY_ADJUSTED":
                _parse_daily(data["Time Series (Daily)"])
            elif request.endpoint == "TIME_SERIES_MONTHLY_ADJUSTED":
                rows = data["Monthly Adjusted Time Series"]
                if not isinstance(rows, dict):
                    raise ValueError
                for session, row in rows.items():
                    _bar(session, row, monthly=True)
            elif request.endpoint in {"INCOME_STATEMENT", "BALANCE_SHEET", "CASH_FLOW"}:
                reports = data["annualReports"]
                if not isinstance(reports, list):
                    raise ValueError
                dates = []
                for row in reports:
                    if (
                        not isinstance(row, dict)
                        or not isinstance(row.get("reportedCurrency"), str)
                        or not row["reportedCurrency"].strip()
                    ):
                        raise ValueError
                    dates.append(date.fromisoformat(row["fiscalDateEnding"]))
                if len(set(dates)) != len(dates):
                    raise ValueError
        elif request.endpoint == "LISTING_STATUS":
            reader = csv.DictReader(io.StringIO(decoded))
            required = {
                "symbol",
                "name",
                "exchange",
                "assetType",
                "ipoDate",
                "delistingDate",
                "status",
            }
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError
            rows = list(reader)
            if not rows:
                raise ValueError
            for row in rows:
                _listing(row)
        else:
            raise ValueError
    except (
        UnicodeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        csv.Error,
    ):
        raise ProviderError("malformed or empty provider response") from None


class Provider:
    """Async client with globally paced request starts and bounded concurrent work.

    `requests_per_minute` must reflect the owner's actual provider subscription.
    No assumption about paid entitlements is made. Retries consume rate budget.
    """

    def __init__(
        self,
        api_key: str,
        *,
        requests_per_minute: float = 5.0,
        concurrency: int = 4,
        attempts: int = 3,
        timeout: float = 30.0,
        transport: Transport = default_transport,
        max_backoff: float = 30,
        jitter: float = 0.25,
    ) -> None:
        if (
            type(concurrency) is not int
            or type(attempts) is not int
            or not math.isfinite(max_backoff)
            or max_backoff <= 0
            or not 0 <= jitter <= 1
            or not api_key
            or not math.isfinite(requests_per_minute)
            or requests_per_minute <= 0
            or concurrency < 1
            or attempts < 1
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("invalid provider configuration")
        self._backoff = max_backoff
        self._jitter = jitter
        self._key = api_key
        self._interval = 60 / requests_per_minute
        self._sem = asyncio.Semaphore(concurrency)
        self._lock = asyncio.Lock()
        self._next = 0.0
        self._concurrency = concurrency
        self._attempts = attempts
        self._timeout = timeout
        self._transport = transport

    @classmethod
    def from_env(cls, **kwargs: Any) -> Provider:
        """Require a newly provisioned credential; do not fall back to legacy keys."""
        key = os.environ.get("ALPHAVANTAGE_API_KEY", "")
        if not key:
            raise ValueError("ALPHAVANTAGE_API_KEY is required")
        return cls(key, **kwargs)

    async def _pace(self) -> None:
        async with self._lock:
            now = time.monotonic()
            await asyncio.sleep(max(0.0, self._next - now))
            self._next = time.monotonic() + self._interval

    async def fetch(self, request: Request) -> Snapshot:
        """Pace each attempt and retry only transient failures within the attempt limit."""
        for attempt in range(self._attempts):
            try:
                async with self._sem:
                    await self._pace()
                    try:
                        data = await asyncio.wait_for(
                            self._transport(
                                {**request.parameters(), "apikey": self._key},
                                self._timeout,
                            ),
                            timeout=self._timeout,
                        )
                    except TimeoutError:
                        raise RetryableError("provider request timed out") from None
                return Snapshot(request, datetime.now(UTC), data)
            except RetryableError:
                if attempt + 1 == self._attempts:
                    raise
                delay = min(self._backoff, 2**attempt)
                await asyncio.sleep(
                    delay * (1 - self._jitter * secrets.randbelow(1001) / 1000)
                )
        raise AssertionError("unreachable retry state")

    async def fetch_many(self, requests: Iterable[Request]) -> list[Snapshot]:
        """All-or-error batch; cancel siblings on failure rather than hiding errors."""
        unique = list(dict.fromkeys(requests))
        iterator = iter(enumerate(unique))
        results: dict[int, Snapshot] = {}

        async def worker() -> None:
            for index, request in iterator:
                results[index] = await self.fetch(request)

        tasks = [
            asyncio.create_task(worker())
            for _ in range(min(len(unique), self._concurrency))
        ]
        try:
            await asyncio.gather(*tasks)
            return [results[index] for index in range(len(unique))]
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise


class SnapshotStore:
    """Local SQLite store, append-only vintages and atomic idempotent writes.

    No SQL identifiers come from provider data. Never delete historical delisted
    securities merely because they leave a current listing snapshot.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._path = path
        self._read_only = read_only
        if read_only:
            if not path.is_file():
                raise FileNotFoundError(path)
            return
        with closing(self._connection()) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS snapshots (
                request_id TEXT NOT NULL, observed_at TEXT NOT NULL, digest TEXT NOT NULL,
                payload BLOB NOT NULL, PRIMARY KEY (request_id, observed_at))""")

    def _connection(self) -> sqlite3.Connection:
        if self._read_only:
            return sqlite3.connect(
                self._path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
            )
        return sqlite3.connect(self._path, timeout=30)

    def write(self, snapshots: Iterable[Snapshot]) -> int:
        """Atomically append records; reject conflicting values for a vintage."""
        count = 0
        if self._read_only:
            raise ValueError("snapshot store is read-only")
        with closing(self._connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for snapshot in snapshots:
                timestamp = snapshot.observed_at.astimezone(UTC).isoformat(
                    timespec="microseconds"
                )
                existing = conn.execute(
                    "SELECT digest FROM snapshots WHERE request_id=? AND observed_at=?",
                    (snapshot.request.identity, timestamp),
                ).fetchone()
                if existing:
                    if existing[0] != snapshot.digest:
                        raise ValueError(
                            "conflicting payload for an existing observation timestamp"
                        )
                    continue
                conn.execute(
                    "INSERT INTO snapshots VALUES (?, ?, ?, ?)",
                    (
                        snapshot.request.identity,
                        timestamp,
                        snapshot.digest,
                        snapshot.payload,
                    ),
                )
                count += 1
        return count

    def as_of(self, request: Request, cutoff: datetime) -> Snapshot | None:
        """Read the latest actually observed response by cutoff, not the latest revision."""
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("cutoff must be timezone aware")
        with closing(self._connection()) as conn:
            row = conn.execute(
                """SELECT observed_at, digest, payload FROM snapshots
                WHERE request_id=? AND observed_at<=? ORDER BY observed_at DESC LIMIT 1""",
                (
                    request.identity,
                    cutoff.astimezone(UTC).isoformat(timespec="microseconds"),
                ),
            ).fetchone()
        if not row:
            return None
        result = Snapshot(request, datetime.fromisoformat(row[0]), row[2])
        if result.digest != row[1]:
            raise ValueError("stored payload hash mismatch")
        return result


@dataclass(frozen=True, slots=True)
class DailyBar:
    """Provider raw OHLCV plus total-return-adjusted close; do not mix price bases."""

    session: date
    open: float
    high: float
    low: float
    close: float
    adjusted_close: float
    volume: int
    dividend: float
    split: float

    def __post_init__(self) -> None:
        prices = (
            self.open,
            self.high,
            self.low,
            self.close,
            self.adjusted_close,
            self.split,
        )
        if (
            not all(math.isfinite(x) and x > 0 for x in prices)
            or self.low > min(self.open, self.close)
            or self.high < max(self.open, self.close)
            or type(self.volume) is not int
            or self.volume < 0
            or not math.isfinite(self.dividend)
            or self.dividend < 0
        ):
            raise ValueError("invalid OHLCV/corporate-action values")


def daily_bars(snapshot: Snapshot) -> tuple[DailyBar, ...]:
    """Parse daily adjusted responses without backfilling or re-adjusting prices."""
    if snapshot.request.endpoint != "TIME_SERIES_DAILY_ADJUSTED":
        raise ValueError("daily adjusted snapshot required")
    return _parse_daily(json.loads(snapshot.payload)["Time Series (Daily)"])


def _bar(session: str, row: dict[str, Any], *, monthly: bool = False) -> DailyBar:
    """Parse raw numeric fields without truncating fractional share volume."""
    volume = float(row["6. volume"])
    if not math.isfinite(volume) or not volume.is_integer():
        raise ValueError("volume must be a finite integer")
    return DailyBar(
        session=date.fromisoformat(session),
        open=float(row["1. open"]),
        high=float(row["2. high"]),
        low=float(row["3. low"]),
        close=float(row["4. close"]),
        adjusted_close=float(row["5. adjusted close"]),
        volume=int(volume),
        dividend=float(row["7. dividend amount"]),
        split=1.0 if monthly else float(row["8. split coefficient"]),
    )


def _parse_daily(rows: Any) -> tuple[DailyBar, ...]:
    if not isinstance(rows, dict):
        raise ValueError("invalid daily time series")
    result = [_bar(session, fields) for session, fields in rows.items()]
    return tuple(sorted(result, key=lambda bar: bar.session))


@dataclass(frozen=True, slots=True)
class Listing:
    """Observed provider listing metadata, not a point-in-time security master."""

    symbol: str
    name: str
    exchange: str
    asset_type: str
    ipo_date: date
    delisting_date: date | None
    status: str

    def __post_init__(self) -> None:
        if (
            not all((self.symbol, self.name, self.exchange, self.asset_type))
            or self.status.lower() not in {"active", "delisted"}
            or (self.delisting_date is not None and self.delisting_date < self.ipo_date)
            or (self.status.lower() == "delisted" and self.delisting_date is None)
        ):
            raise ValueError("invalid listing metadata")


def listings(snapshot: Snapshot) -> tuple[Listing, ...]:
    """Keep all statuses and asset types; no destructive symbol-name heuristic."""
    if snapshot.request.endpoint != "LISTING_STATUS":
        raise ValueError("listing snapshot required")
    reader = csv.DictReader(io.StringIO(snapshot.payload.decode("utf-8-sig")))
    return tuple(_listing(row) for row in reader)


def _listing(row: dict[str, str]) -> Listing:
    return Listing(
        row["symbol"],
        row["name"],
        row["exchange"],
        row["assetType"],
        date.fromisoformat(row["ipoDate"]),
        None
        if row["delistingDate"].lower() in {"", "null"}
        else date.fromisoformat(row["delistingDate"]),
        row["status"],
    )
