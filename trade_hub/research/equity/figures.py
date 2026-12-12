"""Private presentation figures from completed conditional stock-study receipts."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trade_hub.data.recovery import digest_file
from trade_hub.research.engine import Result
from trade_hub.research.provenance import experiment_record

from .accounting import stock_metrics


def benchmark_account(
    returns: pd.Series, risk_free: pd.Series, *, invested: bool
) -> Result:
    """No-fee comparator entered at the same first session close as stock accounts.

    Raw French factors remain unchanged. The initial close-to-close return is
    excluded because no comparator position existed at the preceding close.
    """
    if (
        returns.empty
        or not returns.index.equals(risk_free.index)
        or not np.isfinite(returns).all()
        or (returns <= -1).any()
    ):
        raise ValueError("complete aligned benchmark returns required")
    r = returns.copy()
    r.iloc[0] = 0.0
    equity = 100000 * (1 + r).cumprod()
    daily = pd.DataFrame(
        {
            "equity": equity,
            "return": r,
            "cash": 0.0 if invested else equity,
            "turnover": 0.0,
            "trade_cost": 0.0,
            "borrow_cost": 0.0,
            "gross": float(invested),
            "net": float(invested),
        },
        index=r.index,
    )
    return Result(
        daily, pd.DataFrame(index=r.index), pd.DataFrame(index=r.index), 100000
    )


def render(study: Path, output: Path) -> None:
    """Plot all hypotheses, uncertainty and execution sensitivity without selecting winners."""
    study_manifest = json.loads((study / "manifest.json").read_text())
    if study_manifest["status"] != "complete":
        raise ValueError("completed study required")
    scope = (
        "Survivor-conditioned reference basket"
        if str(study_manifest.get("study_role", "")).startswith("vendor_sensitivity")
        else "Conditional research fixture/cohort"
    )
    cohort_label = ", ".join(study_manifest.get("symbols", []))
    summary = pd.read_csv(study / "summary.csv")
    plan = {
        "scope": "private aggregate figures; conditional cohort, not investable alpha",
        "study_manifest_sha256": digest_file(study / "manifest.json"),
        "summary_sha256": digest_file(study / "summary.csv"),
        "matplotlib": version("matplotlib"),
    }
    with (
        experiment_record(output, plan),
        plt.rc_context(
            {
                "font.family": "DejaVu Sans",
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": True,
                "grid.alpha": 0.2,
                "figure.dpi": 140,
            }
        ),
    ):
        order = summary.strategy.drop_duplicates().tolist()
        fig, axes = plt.subplots(
            1, 2, figsize=(14, 8), sharey=True, layout="constrained"
        )
        for ax, phase in zip(axes, ("development", "holdout")):
            rows = (
                summary[(summary.phase == phase) & (summary.trade_bps == 5)]
                .set_index("strategy")
                .reindex(order)
            )
            values = rows.cagr.to_numpy() * 100
            ax.barh(
                np.arange(len(order)),
                values,
                color=["#137c8b" if x >= 0 else "#bf493c" for x in values],
            )
            ax.set(
                yticks=np.arange(len(order)),
                yticklabels=order,
                xlabel="CAGR (%)",
                title=f"{phase.title()} · 5 bps one-way cost",
            )
            ax.axvline(0, color="#333333", linewidth=0.8)
        axes[0].invert_yaxis()
        fig.suptitle(
            f"{scope} · all maintained strategies\n{cohort_label} · no broad-market alpha inference",
            fontsize=15,
        )
        fig.savefig(output / "all-strategy-cagr.png")
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
        groups = (
            order[:5],
            order[5:10],
            order[10:],
            ["buy_hold", "momentum", "fip_combined", "fip_momentum"],
        )
        for ax, group in zip(axes.flat, groups):
            for kind in group:
                daily = pd.read_parquet(
                    study / "holdout" / "cost_5bps" / kind / "daily.parquet"
                )
                ax.plot(daily.index, daily.equity / 100000, label=kind, linewidth=1)
            benchmark = pd.read_parquet(study / "holdout-benchmarks.parquet")
            market_account = benchmark_account(
                benchmark.market_total_return, benchmark.RF, invested=True
            )
            ax.plot(
                benchmark.index,
                market_account.daily.equity / 100000,
                color="black",
                linestyle="--",
                label="French market (no fees)",
                linewidth=1,
            )
            ax.set(yscale="log", ylabel="Wealth / initial equity (log scale)")
            ax.legend(fontsize=8)
        fig.suptitle(
            f"2015–2024 chronological holdout · {scope.lower()}\n{cohort_label} · hypothetical costs/borrow, uncertified execution",
            fontsize=14,
        )
        fig.savefig(output / "holdout-wealth.png")
        plt.close(fig)
        inference = pd.read_csv(study / "primary-inference.csv")
        fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
        labels = []
        for i, (_, row) in enumerate(inference.iterrows()):
            ax.plot([row.ci_lower * 100, row.ci_upper * 100], [i, i], color="#476b91")
            ax.scatter([row.annual_mean_excess * 100], [i], color="#163f65", s=25)
            labels.append(f"{row.phase} · {row.strategy} · {row.trade_bps:g} bps")
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Annual arithmetic return difference from momentum (%)",
            title=f"Frozen FIP contrasts · exploratory circular-block 95% intervals\n{scope}; global Holm results in accompanying table",
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.invert_yaxis()
        fig.savefig(output / "primary-uncertainty.png")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
        rows = (
            summary[summary.phase == "holdout"]
            .pivot(index="strategy", columns="trade_bps", values="cagr")
            .reindex(order)
        )
        rows.mul(100).plot.bar(ax=ax, color=["#245c6a", "#5aa7a7", "#d5a35d"], rot=45)
        ax.set(
            ylabel="CAGR (%)",
            xlabel="",
            title=f"Holdout transaction-cost sensitivity · {scope.lower()}",
        )
        ax.legend(title="One-way bps")
        fig.savefig(output / "cost-sensitivity.png")
        plt.close(fig)
        lines = [
            "# Private conditional stock research outputs",
            "",
            "Source-conditioned legacy symbol tracks; these results do not certify a survivorship-free universe, historical executable prices, locates or complete distributions.",
            "",
            "## Holdout at 5 bps",
            "",
            "| Strategy | CAGR | Volatility | Sharpe (RF excess) | Sortino (zero MAR) | Max drawdown | Annual turnover |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        rows = summary[(summary.phase == "holdout") & (summary.trade_bps == 5)]
        for _, row in rows.iterrows():
            lines.append(
                f"| {row.strategy} | {row.cagr:.2%} | {row.annual_volatility:.2%} | {row.sharpe_rf_excess:.3f} | {row.sortino_zero_mar:.3f} | {row.max_drawdown:.2%} | {row.annual_turnover:.2f} |"
            )
        lines += [
            "",
            "All periods, costs, exposures and nominal costs: ../summary.csv. Factor attribution: ../factor-attribution.csv. Every hypothesis and adjusted p-value: ../primary-inference.csv. Independent account differences: ../independent-checks.csv. Lifecycle capacity/borrow scenarios: ../lifecycle-summary.csv. Development selection folds and every trial are retained separately; their independently initialised accounts must not be compounded into one investment history.",
            "",
            "![All strategies](all-strategy-cagr.png)",
            "",
            "![Holdout wealth](holdout-wealth.png)",
            "",
            "![Uncertainty](primary-uncertainty.png)",
            "",
            "![Costs](cost-sensitivity.png)",
        ]
        (output / "report.md").write_text("\n".join(lines) + "\n")
        benchmark_rows = []
        for phase in summary.phase.drop_duplicates():
            raw = pd.read_parquet(study / f"{phase}-benchmarks.parquet")
            for name, returns, invested in (
                ("French_market_no_fees", raw.market_total_return, True),
                ("French_RF_cash_comparator", raw.RF, False),
            ):
                account = benchmark_account(returns, raw.RF, invested=invested)
                benchmark_rows.append(
                    {
                        "phase": phase,
                        "benchmark": name,
                        "entry": "first session close; first return zero",
                        **stock_metrics(account, raw.RF),
                    }
                )
        pd.DataFrame(benchmark_rows).to_csv(
            output / "benchmark-summary.csv", index=False
        )
        (output / "output-hashes.json").write_text(
            json.dumps(
                {
                    p.name: digest_file(p)
                    for p in sorted(output.iterdir())
                    if p.is_file() and p.name != "manifest.json"
                },
                indent=2,
            )
            + "\n"
        )


def main() -> None:
    """Render private diagnostics for a completed conditional study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.study, args.output)


if __name__ == "__main__":
    main()
