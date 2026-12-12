"""Exploratory dependence sensitivity on an existing frozen industry experiment.

No strategy is selected or rerun. A used holdout remains used: these diagnostics
cannot create an untouched confirmatory sample or an investable return claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import source_hash, strategies
from .factor_model import factor_regression
from .industry_study import parse_factors
from .provenance import experiment_record
from .validation import holm_adjust, paired_block_bootstrap

BLOCKS = (5, 10, 21, 63)
HAC_LAGS = (0, 5, 21)


def run_diagnostics(study: Path, factor_archive: Path, output: Path) -> None:
    """Report all fixed FIP contrasts, global multiplicity and factor sensitivity.

    Verify source archive identity and session alignment, use the entire existing
    experiment, and retain adverse outcomes. RF-adjusted Sharpe is descriptive;
    the original account still earns zero cash interest.
    """
    original = json.loads((study / "manifest.json").read_text())
    data = factor_archive.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != original["data"]["factor_archive"]["sha256"]:
        raise ValueError("factor archive differs from original study")
    factors = parse_factors(data)
    summary = pd.read_csv(study / "summary.csv")
    required = {"phase", "strategy", "trade_bps"}
    if (
        not required.issubset(summary.columns)
        or summary.duplicated(list(required)).any()
    ):
        raise ValueError("invalid or duplicate experiment rows")
    plan = {
        "scope": "exploratory diagnostics of previously used data; no strategy selection",
        "research_source_sha256": source_hash(),
        "blocks": list(BLOCKS),
        "bootstrap_draws": 2000,
        "seed": 42,
        "hac_lags": list(HAC_LAGS),
        "study_manifest_sha256": hashlib.sha256(
            (study / "manifest.json").read_bytes()
        ).hexdigest(),
        "factor_archive_sha256": digest,
        "daily_input_sha256": {},
    }
    hashes: dict[str, str] = {}
    accounts: dict[tuple[str, float, str], pd.Series] = {}
    for row in summary.itertuples(index=False):
        phase = str(row.phase)
        name = str(row.strategy)
        if not isinstance(row.trade_bps, int | float) or not np.isfinite(row.trade_bps):
            raise ValueError("invalid trading cost")
        cost = float(row.trade_bps)
        if phase not in {"development", "holdout"}:
            raise ValueError("unknown experiment phase")
        # Resolve paths from validated labels, never arbitrary CSV path fragments.
        if name not in {s.kind for s in strategies()}:
            raise ValueError("unknown strategy")
        path = study / phase / f"cost_{cost:g}bps" / name / "daily.csv"
        hashes[str(path.relative_to(study))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        daily = pd.read_csv(path, index_col="date", parse_dates=True)["return"]
        if not daily.index.is_unique or not daily.index.is_monotonic_increasing:
            raise ValueError("invalid account calendar")
        if not daily.index.isin(factors.index).all():
            raise ValueError("missing factor sessions")
        accounts[(phase, cost, name)] = daily
    plan["daily_input_sha256"] = hashes
    with experiment_record(output, plan):
        contrasts: list[dict[str, object]] = []
        diagnostics: list[dict[str, object]] = []
        for (phase, cost, name), returns in accounts.items():
            aligned = factors.loc[returns.index]
            excess = returns - aligned.RF
            volatility = float(excess.std(ddof=1))
            common = {"phase": phase, "trade_bps": cost, "strategy": name}
            for lags in HAC_LAGS:
                diagnostics.append(
                    {
                        **common,
                        "hac_lags": lags,
                        "excess_sharpe_rf": float(
                            excess.mean() / volatility * np.sqrt(252)
                        )
                        if volatility
                        else None,
                        "annual_mean_excess_market": float(
                            (returns - aligned.RF - aligned["Mkt-RF"]).mean() * 252
                        ),
                        **factor_regression(returns, aligned, lags=lags),
                    }
                )
            if name not in {"fip_combined", "fip_momentum"}:
                continue
            for block in BLOCKS:
                contrasts.append(
                    {
                        **common,
                        "block": block,
                        **paired_block_bootstrap(
                            returns,
                            accounts[(phase, cost, "momentum")],
                            block=block,
                            draws=2000,
                        ),
                    }
                )
        comparisons = pd.DataFrame(contrasts)
        comparisons["p_holm_all_contrasts_and_blocks"] = holm_adjust(
            comparisons.p_positive.tolist()
        )
        comparisons["p_holm_all_contrasts_within_block"] = comparisons.groupby("block")[
            "p_positive"
        ].transform(lambda p: holm_adjust(p.tolist()))
        comparisons.to_csv(output / "fip_dependence.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(output / "factor_sensitivity.csv", index=False)


def main() -> None:
    """Recompute dependence diagnostics from an existing industry study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--factor-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_diagnostics(args.study, args.factor_archive, args.output)
    print(
        "Completed exploratory dependence and factor diagnostics; no new confirmation sample."
    )


if __name__ == "__main__":
    main()
