"""Causal forward wealth indices from raw closes and explicit distributions.

Source split coefficients are never silently rounded. Dividends are interpreted
per post-split share on the ex-date, reinvested at that day's close. No value or
return is created for an unknown intervening exchange session.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd

from .recovery_audit import session_calendar


def reconstruct_track(raw: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Reconstruct one *legacy symbol track*, retaining gaps as invalid returns.

    For split S new shares per old share and dividend D per new share:
    G_t = S_t (C_t + D_t) / C_(t-1). Split-only G_t = S_t C_t/C_(t-1).
    Wealth restarts at 100 after a gap in a new segment; segment boundaries
    must never be joined in a backtest. First-row corporate actions cannot be
    applied without a prior holding and are retained only as source metadata.
    """
    required = {
        "fiscal_date_ending",
        "close",
        "dividend_amount",
        "split_coefficient",
        "symbol",
    }
    if (
        calendar.empty
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
        or calendar.hasnans
        or calendar.tz is not None
        or not calendar.equals(calendar.normalize())
    ):
        raise ValueError("unique increasing timezone-naive exchange sessions required")
    if (
        not required.issubset(raw.columns)
        or raw.symbol.isna().any()
        or raw.symbol.nunique() != 1
    ):
        raise ValueError("exactly one symbol track and raw action fields required")
    frame = raw.sort_values("fiscal_date_ending").copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.fiscal_date_ending))
    if not frame.index.is_unique or not frame.index.isin(calendar).all():
        raise ValueError("unique observed exchange sessions required")
    values = frame[["close", "dividend_amount", "split_coefficient"]].to_numpy(
        dtype=float
    )
    if (
        not np.isfinite(values).all()
        or (values[:, 0] <= 0).any()
        or (values[:, 1] < 0).any()
        or (values[:, 2] <= 0).any()
    ):
        raise ValueError("invalid price/action fields")
    ordinals = calendar.get_indexer(frame.index)
    contiguous = np.r_[False, np.diff(ordinals) == 1]
    previous = frame.close.astype(float).shift(1)
    split_gross = (
        frame.close.astype(float) * frame.split_coefficient.astype(float) / previous
    ).where(contiguous)
    total_gross = (
        (frame.close.astype(float) + frame.dividend_amount.astype(float))
        * frame.split_coefficient.astype(float)
        / previous
    ).where(contiguous)
    segment = np.cumsum(~contiguous)
    result = frame.copy()
    result["segment"] = segment
    result["session_distance"] = np.r_[np.nan, np.diff(ordinals)]
    result["split_gross_return"] = split_gross
    result["total_gross_return"] = total_gross
    result["split_index"] = split_gross.fillna(1).groupby(segment).cumprod() * 100
    result["total_return_index"] = (
        total_gross.fillna(1).groupby(segment).cumprod() * 100
    )
    result["near_rational_split"] = [
        abs(float(Fraction(str(x)).limit_denominator(1000)) - float(x)) > 0
        and abs(float(Fraction(str(x)).limit_denominator(1000)) / float(x) - 1) < 2e-6
        for x in frame.split_coefficient
    ]
    return result


def share_wealth_reference(
    close: list[Decimal], dividends: list[Decimal], splits: list[Decimal]
) -> list[Decimal]:
    """Independent exact-decimal shares ledger for a complete contiguous track."""
    if not len(close) == len(dividends) == len(splits) or not close:
        raise ValueError("aligned nonempty observations required")
    if (
        any(
            not value.is_finite()
            for values in (close, dividends, splits)
            for value in values
        )
        or close[0] <= 0
        or dividends[0] < 0
        or splits[0] <= 0
    ):
        raise ValueError("invalid initial corporate action")
    shares = Decimal(100) / close[0]
    wealth = [Decimal(100)]
    for price, distribution, split in zip(close[1:], dividends[1:], splits[1:]):
        if price <= 0 or distribution < 0 or split <= 0:
            raise ValueError("invalid corporate action")
        shares *= split
        cash = shares * distribution
        shares += cash / price
        wealth.append(shares * price)
    return wealth


__all__ = ["reconstruct_track", "share_wealth_reference", "session_calendar"]
