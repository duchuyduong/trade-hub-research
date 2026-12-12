"""Exchange explicit raw OHLCV bars and dated target weights as plain JSON."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..research.engine import Strategy, target_weights, validate_prices


def export_plan(
    levels: pd.DataFrame, bars: dict[str, pd.DataFrame], spec: Strategy, path: Path
) -> None:
    """Require complete raw bars separately from signal wealth. Never infer opens."""
    p = validate_prices(levels)
    if set(bars) != set(p.columns):
        raise ValueError("asset mismatch")
    data = {}
    for s in p.columns:
        f = bars[s]
        if not f.index.equals(p.index) or list(f.columns) != [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]:
            raise ValueError("calendar or schema mismatch")
        x = f.to_numpy(dtype=float)
        if (
            not np.isfinite(x).all()
            or (x[:, :4] <= 0).any()
            or (x[:, 4] < 0).any()
            or (x[:, 1] < x[:, [0, 3]].max(axis=1)).any()
            or (x[:, 2] > x[:, [0, 3]].min(axis=1)).any()
        ):
            raise ValueError("invalid bars")
        data[s] = x.tolist()
    dates = [str(t.date()) for t in p.index]
    first = 0 if spec.kind == "buy_hold" else spec.lookback + spec.skip
    if first >= len(p) - 1:
        raise ValueError("no possible fill")
    targets = {
        dates[i]: target_weights(p.iloc[: i + 1], spec).to_dict()
        for i in range(
            first, len(p) - 1, len(p) if spec.kind == "buy_hold" else spec.rebalance
        )
    }
    with path.open("x") as out:
        json.dump(
            dict(
                dates=dates,
                bars=data,
                targets=targets,
                spec=asdict(spec),
                levels_sha256=hashlib.sha256(p.to_csv().encode()).hexdigest(),
            ),
            out,
            allow_nan=False,
            sort_keys=True,
        )


def fixture(path: Path) -> None:
    """Artificial constant intraday paths for a matched next-open comparison."""
    dates = pd.date_range("2024-01-02", periods=4)
    p = pd.DataFrame({"A": [10.0, 10.0, 11.0, 12.0]}, index=dates)
    raw = pd.DataFrame({k: p.A for k in ["open", "high", "low", "close"]})
    raw["volume"] = 1000
    export_plan(p, {"A": raw}, Strategy("buy_hold"), path)


if __name__ == "__main__":
    import sys

    fixture(Path(sys.argv[1]))
