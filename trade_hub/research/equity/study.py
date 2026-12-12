"""Frozen, conditional individual-stock study; no provider or database calls."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

import pandas as pd

from trade_hub.data.recovery import digest_file
from trade_hub.research.__main__ import strategies
from trade_hub.research.engine import Costs, backtest, validate_prices
from trade_hub.research.factor_model import factor_regression
from trade_hub.research.industry_study import parse_factors
from trade_hub.research.market import Execution, simulate
from trade_hub.research.provenance import experiment_record
from trade_hub.research.validation import (
    holm_adjust,
    paired_block_bootstrap,
    walk_forward,
)

from .acceptance import require_acceptance
from .accounting import share_ledger, stock_metrics, verify_account
from .dataset import observed_cohort_tape

PERIODS = (
    ("development", "2005-01-03", "2014-12-31"),
    ("holdout", "2015-01-02", "2024-10-25"),
    ("full", "2005-01-03", "2024-10-25"),
)
SENSITIVITY_PERIODS = (
    ("development", "2012-01-03", "2014-12-31"),
    ("holdout", "2015-01-02", "2024-10-25"),
    ("full", "2012-01-03", "2024-10-25"),
)
SCENARIOS = {
    "base_hypothetical_borrow": (Execution(), True),
    "stress_hypothetical_borrow": (
        Execution(trade_bps=20, impact_bps=100, borrow_bps=500, participation=0.005),
        True,
    ),
    "base_no_borrow": (Execution(), False),
}


def run_study(
    panel: Path,
    factor_archive: Path,
    output: Path,
    protocol: Path,
    acceptance: Path,
    *,
    periods: tuple[tuple[str, str, str], ...] = PERIODS,
    lifecycle: bool = True,
    rolling: bool = True,
    draws: int = 2000,
) -> None:
    """Execute every frozen account and retain failures, daily ledgers and inference.

    The primary Holm family comprises two contrasts * three costs * two phases.
    Full-period overlapping results are descriptive only. Lifecycle marks are
    observed complete legacy symbol tracks, not certified issuer lifecycles.
    """
    allowed_roles: tuple[str, ...]
    if periods == PERIODS:
        allowed_roles = ("primary_conditional_cohort",)
    elif periods == SENSITIVITY_PERIODS:
        allowed_roles = ("vendor_sensitivity_source", "vendor_sensitivity_reference")
    else:
        raise ValueError(
            "study periods must match a frozen protocol; no holdout retuning"
        )
    accepted = require_acceptance(
        panel, acceptance, protocol=protocol, allowed_roles=allowed_roles
    )
    prices = validate_prices(pd.read_parquet(panel / "total_return_panel.parquet"))
    volume = pd.read_parquet(panel / "raw_dollar_volume.parquet").reindex(
        columns=prices.columns
    )
    factors = parse_factors(
        factor_archive.read_bytes(),
        str(prices.index[0].date()),
        str(prices.index[-1].date()),
    ).reindex(prices.index)
    if factors.isna().any().any():
        raise ValueError(
            "missing factor/benchmark sessions; no silent calendar intersection"
        )
    specs = strategies()
    plan = {
        "scope": "exploratory conditional legacy-symbol cohort; source not certified survivorship-free",
        "acceptance_sha256": digest_file(acceptance),
        "study_role": accepted.get("study_role"),
        "panel_sha256": digest_file(panel / "total_return_panel.parquet"),
        "volume_sha256": digest_file(panel / "raw_dollar_volume.parquet"),
        "factor_sha256": digest_file(factor_archive),
        "protocol_sha256": digest_file(protocol),
        "symbols": list(prices.columns),
        "periods": periods,
        "strategies": [asdict(spec) for spec in specs],
        "cost_bps": [0, 5, 20],
        "borrow_bps": 100,
        "cash_financing": "zero; no broker collateral/locate data",
        "bootstrap": {
            "draws": draws,
            "block": 10,
            "seed": 42,
            "holm_family": "both primary hypotheses, all costs and development/holdout",
        },
        "lifecycle": {
            name: {**asdict(ex), "hypothetical_borrow": borrow}
            for name, (ex, borrow) in SCENARIOS.items()
        }
        if lifecycle
        else False,
        "development_only_walk_forward": rolling,
    }
    with experiment_record(output, plan):
        output.chmod(0o700)
        summary: list[dict[str, object]] = []
        checks: list[dict[str, object]] = []
        inference: list[dict[str, object]] = []
        sensitivity: list[dict[str, object]] = []
        attribution: list[dict[str, object]] = []
        ledger: list[dict[str, object]] = []
        dynamic: list[dict[str, object]] = []
        tapes = (
            {
                flag: observed_cohort_tape(prices, volume, hypothetical_borrow=flag)
                for flag in (False, True)
            }
            if lifecycle
            else {}
        )
        for phase, first, last in periods:
            dates = prices.index[(prices.index >= first) & (prices.index <= last)]
            if (
                dates.empty
                or dates[0] != pd.Timestamp(first)
                or dates[-1] != pd.Timestamp(last)
            ):
                raise ValueError("period bounds must be observed sessions")
            start = int(prices.index.get_indexer([dates[0]])[0])
            end = int(prices.index.get_indexer([dates[-1]])[0]) + 1
            benchmark = factors.loc[dates].copy()
            benchmark["market_total_return"] = benchmark["Mkt-RF"] + benchmark.RF
            benchmark.to_parquet(output / f"{phase}-benchmarks.parquet")
            for level in (0.0, 5.0, 20.0):
                costs = Costs(level, 100)
                returns: dict[str, pd.Series] = {}
                for spec in specs:
                    identity = {
                        "phase": phase,
                        "strategy": spec.kind,
                        "trade_bps": level,
                    }
                    folder = output / phase / f"cost_{level:g}bps" / spec.kind
                    folder.mkdir(parents=True)
                    try:
                        result = backtest(prices, spec, costs, start=start, end=end)
                        reference = share_ledger(prices, spec, costs, start, end)
                        checks.append({**identity, **verify_account(result, reference)})
                        for name, frame in (
                            ("daily", result.daily),
                            ("weights", result.weights),
                            ("trades", result.trades),
                            ("independent-share-ledger", reference),
                        ):
                            frame.to_parquet(folder / f"{name}.parquet")
                        returns[spec.kind] = result.daily["return"]
                        summary.append(
                            {**identity, **stock_metrics(result, benchmark.RF)}
                        )
                        for lag in (0, 5, 21):
                            attribution.append(
                                {
                                    **identity,
                                    "hac_lags": lag,
                                    **factor_regression(
                                        returns[spec.kind],
                                        benchmark[["Mkt-RF", "SMB", "HML", "RF"]],
                                        lags=lag,
                                    ),
                                }
                            )
                        ledger.append({**identity, "status": "complete"})
                    except (ValueError, ArithmeticError, AssertionError) as exc:
                        ledger.append(
                            {
                                **identity,
                                "status": "failed",
                                "error_type": type(exc).__name__,
                            }
                        )
                        pd.DataFrame(ledger).to_csv(
                            output / "run-ledger.csv", index=False
                        )
                        raise
                if phase in ("development", "holdout"):
                    for kind in ("fip_combined", "fip_momentum"):
                        identity = {
                            "phase": phase,
                            "strategy": kind,
                            "comparator": "momentum",
                            "trade_bps": level,
                        }
                        inference.append(
                            {
                                **identity,
                                **paired_block_bootstrap(
                                    returns[kind], returns["momentum"], draws=draws
                                ),
                            }
                        )
                        for block in (5, 21, 63):
                            sensitivity.append(
                                {
                                    **identity,
                                    "block": block,
                                    **paired_block_bootstrap(
                                        returns[kind],
                                        returns["momentum"],
                                        draws=draws,
                                        block=block,
                                    ),
                                }
                            )
            if lifecycle:
                for scenario, (execution, borrow) in SCENARIOS.items():
                    for spec in specs:
                        result = simulate(
                            tapes[borrow], spec, execution, start=start, end=end
                        )
                        folder = output / "lifecycle" / phase / scenario / spec.kind
                        folder.mkdir(parents=True)
                        for name, frame in (
                            ("daily", result.daily),
                            ("weights", result.weights),
                            ("trades", result.trades),
                        ):
                            frame.to_parquet(folder / f"{name}.parquet")
                        dynamic.append(
                            {
                                "phase": phase,
                                "scenario": scenario,
                                "strategy": spec.kind,
                                **stock_metrics(result, benchmark.RF),
                                "unfilled_notional_sum": float(
                                    result.daily.unfilled_notional.sum()
                                ),
                                "max_gross_breach": float(
                                    result.daily.gross_cap_breach.max()
                                ),
                                "max_unlocated_short": float(
                                    result.daily.unlocated_short_gross.max()
                                ),
                                "max_stale_gross": float(
                                    result.daily.stale_gross.max()
                                ),
                            }
                        )
            pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
            pd.DataFrame(ledger).to_csv(output / "run-ledger.csv", index=False)
            pd.DataFrame(checks).to_csv(output / "independent-checks.csv", index=False)
            pd.DataFrame(attribution).to_csv(
                output / "factor-attribution.csv", index=False
            )
            pd.DataFrame(dynamic).to_csv(output / "lifecycle-summary.csv", index=False)
        for item, adjusted in zip(
            inference, holm_adjust([cast(float, x["p_positive"]) for x in inference])
        ):
            item["p_holm_global_primary_family"] = adjusted
        pd.DataFrame(inference).to_csv(output / "primary-inference.csv", index=False)
        pd.DataFrame(sensitivity).to_csv(
            output / "bootstrap-sensitivity.csv", index=False
        )
        if rolling:
            development = next(
                (first, last)
                for phase, first, last in periods
                if phase == "development"
            )
            # Slice the data before passing to selection: holdout never enters this call.
            folds, trials = walk_forward(
                prices.loc[
                    (prices.index >= development[0]) & (prices.index <= development[1])
                ],
                specs,
                Costs(5, 100),
            )
            folds.to_csv(output / "development-walk-forward-folds.csv", index=False)
            trials.to_csv(output / "development-walk-forward-trials.csv", index=False)
        (output / "output-hashes.json").write_text(
            json.dumps(
                {
                    str(path.relative_to(output)): digest_file(path)
                    for path in sorted(output.rglob("*"))
                    if path.is_file()
                    and path.name != "manifest.json"
                    and "spill" not in path.parts
                },
                indent=2,
            )
            + "\n"
        )


def main() -> None:
    """Check the receipt and evaluate only the specified frozen study role."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--factors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol", type=Path, default=Path("docs/historical-equity-protocol.md")
    )
    parser.add_argument("--no-lifecycle", action="store_true")
    parser.add_argument("--no-walk-forward", action="store_true")
    parser.add_argument(
        "--vendor-sensitivity",
        action="store_true",
        help="use the frozen six-name amendment periods, without replacing the primary cohort",
    )
    args = parser.parse_args()
    run_study(
        args.panel,
        args.factors,
        args.output,
        args.protocol,
        args.acceptance,
        periods=SENSITIVITY_PERIODS if args.vendor_sensitivity else PERIODS,
        lifecycle=not args.no_lifecycle,
        rolling=not args.no_walk_forward,
    )


if __name__ == "__main__":
    main()
