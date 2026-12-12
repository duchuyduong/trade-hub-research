"""Point-in-time accrual research signals using explicitly dated filing vintages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from .engine import Strategy


@dataclass(frozen=True, slots=True)
class Filing:
    """Normalised annual statement; source units/currency must be consistent.

    The availability timestamp is the verified public filing time, not fiscal
    year end or provider retrieval time. Restatements are additional vintages.
    """

    security_id: str
    fiscal_end: date
    available_at: datetime
    total_assets: float
    total_liabilities: float
    current_assets: float
    current_liabilities: float
    cash_and_short_investments: float
    current_debt: float
    tax_payable: float
    total_debt: float
    depreciation: float

    def __post_init__(self) -> None:
        if (
            not self.security_id
            or self.available_at.tzinfo is None
            or self.available_at.utcoffset() is None
            or self.available_at.date() < self.fiscal_end
        ):
            raise ValueError(
                "filing requires stable ID and verified availability after fiscal end"
            )
        numeric = [getattr(self, f.name) for f in fields(self)[3:]]
        if (
            not all(np.isfinite(x) and x >= 0 for x in numeric)
            or self.total_assets <= 0
            or self.current_assets > self.total_assets
            or self.current_liabilities > self.total_liabilities
            or self.cash_and_short_investments > self.current_assets
            or self.current_debt + self.tax_payable > self.current_liabilities
            or self.current_debt > self.total_debt
            or self.total_debt > self.total_liabilities
        ):
            raise ValueError("inconsistent normalised statement")


class FilingBook:
    """Immutable versioned filing collection; select only information available by cutoff."""

    def __init__(self, filings: Iterable[Filing]) -> None:
        self._filings = tuple(filings)
        keys = [
            (f.security_id, f.fiscal_end, f.available_at.astimezone(UTC))
            for f in self._filings
        ]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate filing vintage")

    def digest(self) -> str:
        """Hash the complete canonical filing-vintage set, including availability."""
        records = sorted(
            self._filings, key=lambda f: (f.security_id, f.fiscal_end, f.available_at)
        )
        serial = []
        for filing in records:
            row = asdict(filing)
            row["fiscal_end"] = filing.fiscal_end.isoformat()
            row["available_at"] = filing.available_at.astimezone(UTC).isoformat()
            serial.append(row)
        return hashlib.sha256(
            json.dumps(serial, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def as_of(self, security_id: str, cutoff: datetime) -> tuple[Filing, ...]:
        """Return the latest public vintage per fiscal end, newest period first."""
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("cutoff must be timezone aware")
        latest: dict[date, Filing] = {}
        for filing in self._filings:
            if filing.security_id != security_id or filing.available_at > cutoff:
                continue
            prior = latest.get(filing.fiscal_end)
            if prior is None or filing.available_at > prior.available_at:
                latest[filing.fiscal_end] = filing
        return tuple(latest[k] for k in sorted(latest, reverse=True))


def accrual_scores(current: Filing, previous: Filing) -> tuple[float, float]:
    """Working-capital accruals (STA-like) and scaled net operating assets.

    STA variant: delta(non-cash current assets - non-debt/non-tax current
    liabilities) minus current-period depreciation, scaled by average assets.
    SNOA variant: operating assets minus operating liabilities over current-period
    total assets. This explicitly specified proxy is not an exact replication of the old
    SNOA code or a published paper's full variable construction.
    """
    age = (current.fiscal_end - previous.fiscal_end).days
    if current.security_id != previous.security_id or not 300 <= age <= 430:
        raise ValueError("require consecutive annual filings for the same security")

    def working(f: Filing) -> float:
        return (
            f.current_assets
            - f.cash_and_short_investments
            - (f.current_liabilities - f.current_debt - f.tax_payable)
        )

    sta = (working(current) - working(previous) - current.depreciation) / (
        (current.total_assets + previous.total_assets) / 2
    )
    snoa = (
        (current.total_assets - current.cash_and_short_investments)
        - (current.total_liabilities - current.total_debt)
    ) / current.total_assets
    return sta, snoa


def accrual_signal(
    book: FilingBook, kind: Literal["sta", "snoa"], *, max_age_days: int = 550
) -> Callable[[pd.DataFrame, pd.Timestamp, Strategy], pd.Series]:
    """Create a causal long-low/short-high signal for the dynamic simulator.

    Use midnight UTC on the decision date as a conservative cutoff: filings on
    that day after midnight become eligible from the following session. No missing values
    are filled with zero, and stale or nonconsecutive filings are excluded.
    """
    if kind not in ("sta", "snoa") or max_age_days < 1:
        raise ValueError("invalid accrual specification")

    def signal(history: pd.DataFrame, as_of: pd.Timestamp, spec: Strategy) -> pd.Series:
        weights = pd.Series(0.0, index=history.columns)
        cutoff = as_of.tz_localize("UTC").to_pydatetime()
        scores = {}
        for symbol in history.columns:
            filings = book.as_of(symbol, cutoff)
            if (
                len(filings) < 2
                or (as_of.date() - filings[0].fiscal_end).days > max_age_days
            ):
                continue
            try:
                scores[symbol] = accrual_scores(filings[0], filings[1])[
                    0 if kind == "sta" else 1
                ]
            except ValueError:
                continue
        ranking = pd.Series(scores, dtype=float).sort_index().sort_values(kind="stable")
        k = min(spec.holdings, len(ranking) // 2)
        if k and ranking.nunique() > 1:
            weights.loc[ranking.index[:k]] = 0.5 / k
            weights.loc[ranking.index[-k:]] = -0.5 / k
        return weights

    return signal
