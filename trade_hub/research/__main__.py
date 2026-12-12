"""Run every fixed strategy on development and chronological holdout periods."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import platform
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from .engine import Costs, Strategy, backtest, metrics, validate_prices
from .provenance import experiment_record, package_source_hash
from .validation import holm_adjust, paired_block_bootstrap, walk_forward


def strategies() -> tuple[Strategy, ...]:
    """Return all 14 predeclared fixed-panel price/benchmark specifications.

    Research defaults come from ``Strategy``. Reversal uses a five-session
    window and interval; trend and covariance strategies use their declared
    shorter formation windows. See docs/strategy-reference.md for a complete
    mapping to equations, allocations and methodological limitations.
    Never choose these parameters using the final evaluation segment.
    """
    return (
        Strategy("buy_hold"),
        Strategy("momentum"),
        Strategy("fip_long"),
        Strategy("fip_short"),
        Strategy("fip_combined"),
        Strategy("mean_reversion", lookback=5, skip=0, rebalance=5),
        Strategy("trend", lookback=126, skip=0),
        Strategy("low_volatility", lookback=63, skip=0),
        Strategy("minimum_variance", lookback=126, skip=0),
        Strategy("risk_parity", lookback=126, skip=0),
        Strategy("beta_neutral_momentum"),
        Strategy("momentum_long"),
        Strategy("momentum_short"),
        Strategy("fip_momentum"),
    )


def synthetic_prices(seed: int = 42) -> pd.DataFrame:
    """Deterministic artificial fixture, never empirical market evidence."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0002, 0.009, (900, 1))
    noise = rng.normal(0, 0.012, (900, 12))
    drift = np.linspace(-0.0003, 0.0005, 12)
    return pd.DataFrame(
        100 * np.exp(np.cumsum(common + noise + drift, axis=0)),
        index=pd.bdate_range("2018-01-01", periods=900),
        columns=[f"S{i:02}" for i in range(12)],
    )


def read_prices(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a wide CSV with date and one adjusted-close column per symbol."""
    data = path.read_bytes()
    header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))), [])
    if not header or header[0] != "date" or len(set(header)) != len(header):
        raise ValueError("CSV requires date first and unique symbol columns")
    p = pd.read_csv(io.BytesIO(data), index_col="date")
    p.index = pd.to_datetime(p.index, format="%Y-%m-%d", errors="raise")
    return validate_prices(p), hashlib.sha256(data).hexdigest()


def read_long_prices(path: Path) -> tuple[pd.DataFrame, str]:
    """Read exact date,symbol,adjusted_close triples; never drop or fill bars."""
    data = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(data), dtype={"symbol": str})
    if list(frame.columns) != ["date", "symbol", "adjusted_close"]:
        raise ValueError("long CSV requires exactly date,symbol,adjusted_close")
    if frame["symbol"].isna().any() or frame["date"].isna().any():
        raise ValueError("missing date or symbol")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol observation")
    panel = frame.pivot(
        index="date", columns="symbol", values="adjusted_close"
    ).sort_index()
    return validate_prices(panel), hashlib.sha256(data).hexdigest()


def source_hash() -> str:
    """Hash every package module, including nested data adapters (scope v2)."""
    return package_source_hash()


def run_suite(
    prices: pd.DataFrame,
    output: Path,
    source: dict[str, object],
    cost_levels: tuple[float, ...] = (0.0, 5.0, 20.0),
    borrow_bps: float = 100.0,
    holdout_fraction: float = 0.3,
    include_walk_forward: bool = False,
) -> list[dict[str, object]]:
    """Run all strategies at all cost levels; save machine-readable audit trails."""
    p = validate_prices(prices)
    specs = strategies()
    warmup = max(s.lookback + s.skip + 1 for s in specs)
    if (
        not 0 < holdout_fraction < 1
        or not cost_levels
        or len(set(cost_levels)) != len(cost_levels)
    ):
        raise ValueError("invalid holdout fraction or cost levels")
    costs = [Costs(level, borrow_bps) for level in cost_levels]
    split = warmup + int((len(p) - warmup) * (1 - holdout_fraction))
    if not warmup + 20 <= split <= len(p) - 20:
        raise ValueError(
            "require at least 20 sessions in both evaluation periods after warmup"
        )
    manifest = {
        "data": source,
        "research_source_sha256": source_hash(),
        "price_panel_sha256": hashlib.sha256(p.to_csv().encode()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "symbols": list(p.columns),
        "first_date": str(p.index[0].date()),
        "last_date": str(p.index[-1].date()),
        "warmup_sessions": warmup,
        "holdout_start": str(p.index[split].date()),
        "holdout_fraction": holdout_fraction,
        "initial_equity": 100000,
        "costs": [asdict(cost) for cost in costs],
        "strategies": [asdict(spec) for spec in specs],
        "sessions": len(p),
        "bootstrap": {
            "block": 10,
            "draws": 1000,
            "seed": 42,
            "family": "phase and cost",
            "fip_incremental_family": ["fip_combined", "fip_momentum"],
        },
        "walk_forward": {
            "enabled": include_walk_forward,
            "train": 252,
            "test": 63,
            "trade_bps": 5,
        },
    }
    with experiment_record(output, manifest):
        rows: list[dict[str, object]] = []
        inference: list[dict[str, object]] = []
        incremental: list[dict[str, object]] = []
        for phase, start, end in (
            ("development", warmup, split),
            ("holdout", split, len(p)),
        ):
            for cost in costs:
                returns: dict[str, pd.Series] = {}
                for spec in specs:
                    result = backtest(p, spec, cost, start=start, end=end)
                    returns[spec.kind] = result.daily["return"]
                    folder = output / phase / f"cost_{cost.trade_bps:g}bps" / spec.kind
                    folder.mkdir(parents=True)
                    result.daily.to_csv(folder / "daily.csv", index_label="date")
                    result.weights.to_csv(folder / "weights.csv", index_label="date")
                    result.trades.to_csv(folder / "trades.csv", index_label="date")
                    rows.append(
                        {
                            "phase": phase,
                            "strategy": spec.kind,
                            "trade_bps": cost.trade_bps,
                            "borrow_bps": borrow_bps,
                            **metrics(result, cost.sessions),
                        }
                    )
                comparisons = [
                    {
                        "phase": phase,
                        "strategy": spec.kind,
                        "trade_bps": cost.trade_bps,
                        **paired_block_bootstrap(
                            returns[spec.kind], returns["buy_hold"]
                        ),
                    }
                    for spec in specs
                    if spec.kind != "buy_hold"
                ]
                for comparison, adjusted in zip(
                    comparisons,
                    holm_adjust([cast(float, c["p_positive"]) for c in comparisons]),
                ):
                    comparison["p_holm_within_phase_cost"] = adjusted
                inference.extend(comparisons)
                # Primary research contrast: information continuity versus an otherwise
                # comparable directional momentum hypothesis. Report both without selecting.
                fip_comparisons = [
                    {
                        "phase": phase,
                        "strategy": name,
                        "comparator": "momentum",
                        "trade_bps": cost.trade_bps,
                        **paired_block_bootstrap(returns[name], returns["momentum"]),
                    }
                    for name in ("fip_combined", "fip_momentum")
                ]
                for comparison, adjusted in zip(
                    fip_comparisons,
                    holm_adjust(
                        [cast(float, c["p_positive"]) for c in fip_comparisons]
                    ),
                ):
                    comparison["p_holm_within_phase_cost"] = adjusted
                incremental.extend(fip_comparisons)
        pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
        pd.DataFrame(inference).to_csv(output / "inference.csv", index=False)
        pd.DataFrame(incremental).to_csv(output / "fip_incremental.csv", index=False)
        if include_walk_forward:
            folds, trials = walk_forward(p, specs, Costs(5.0, borrow_bps))
            folds.to_csv(output / "walk_forward_folds.csv", index=False)
            trials.to_csv(output / "walk_forward_trials.csv", index=False)
    return rows


def main() -> None:
    """Run the fixed-panel suite with artificial or explicitly supplied prices."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prices", type=Path, help="wide adjusted-close CSV")
    inputs.add_argument(
        "--long-prices", type=Path, help="long CSV: date,symbol,adjusted_close"
    )
    inputs.add_argument(
        "--synthetic", action="store_true", help="artificial smoke-test data only"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new results directory"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=[0.0, 5.0, 20.0])
    parser.add_argument("--borrow-bps", type=float, default=100.0)
    parser.add_argument("--holdout-fraction", type=float, default=0.3)
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="add rolling training-only selection study",
    )
    args = parser.parse_args()
    if args.synthetic:
        prices = synthetic_prices(args.seed)
        source = {"kind": "synthetic", "seed": args.seed, "empirical": False}
    else:
        path = args.prices or args.long_prices
        prices, digest = read_prices(path) if args.prices else read_long_prices(path)
        source = {
            "kind": "user_supplied",
            "filename": path.name,
            "sha256": digest,
            "provenance_and_licence": "not independently verified",
        }
    rows = run_suite(
        prices,
        args.output,
        source,
        tuple(args.cost_bps),
        args.borrow_bps,
        args.holdout_fraction,
        args.walk_forward,
    )
    print(f"Completed {len(rows)} simulations; results: {args.output}")


if __name__ == "__main__":
    main()
