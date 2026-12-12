"""Artificial comparison evidence; never a downloaded or historical dataset."""

import json
from pathlib import Path

import pandas as pd


def comparison_fixture(
    root: Path,
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    output: Path | None = None,
) -> Path:
    """Produce internally consistent synthetic source/return/liquidity evidence."""
    output = output or root / "comparisons"
    output.mkdir(exist_ok=True)
    reports = []
    for symbol in prices.columns:
        close = prices[symbol]
        frame = pd.DataFrame(
            {
                "symbol": symbol,
                "close": close,
                "volume": volume[symbol] / close,
                "total_gross_return": close / close.shift(1),
                "reference_forward_gross": close / close.shift(1),
            },
            index=prices.index,
        )
        frame.to_parquet(output / f"{symbol}-comparison.parquet")
        reports.append(
            {
                "symbol": symbol,
                "status": "compared",
                "missing_reference_sessions": 0,
                "action_ratio_mismatches_above_1bp": 0,
            }
        )
    (output / "manifest.json").write_text(
        '{"status":"complete","scope":"artificial fixture"}'
    )
    (output / "validation.json").write_text(json.dumps(reports))
    return output
