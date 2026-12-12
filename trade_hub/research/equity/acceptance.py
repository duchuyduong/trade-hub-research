"""Fail-closed empirical acceptance; an observed price is not a validated return."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from trade_hub.data.recovery import digest_file
from trade_hub.research.__main__ import strategies
from trade_hub.research.engine import validate_prices
from trade_hub.research.provenance import experiment_record

from .dataset import DataBlocked

ROLES = (
    "primary_conditional_cohort",
    "vendor_sensitivity_source",
    "vendor_sensitivity_reference",
)


def evidence_file(path: Path) -> dict[str, str]:
    """Bind exact bytes, not a claim of ownership or authenticated market truth."""
    return {"path": str(path.resolve()), "sha256": digest_file(path)}


def assess(
    panel: Path,
    comparisons: Path,
    output: Path,
    *,
    study_role: str,
    protocol: Path | None = None,
) -> None:
    """Block missing reference coverage or unresolved reported action conflicts.

    Passing is conditional permission for exploratory vendor sensitivity only.
    It does not authenticate either vendor, full distribution treatment, licences,
    issuer identities, point-in-time membership or historical execution.
    """
    if study_role not in ROLES:
        raise DataBlocked("unknown study role")
    protocol = protocol or Path(
        "docs/historical-equity-protocol.md"
        if study_role == ROLES[0]
        else "docs/historical-equity-amendment.md"
    )
    prices = validate_prices(pd.read_parquet(panel / "total_return_panel.parquet"))
    volume = pd.read_parquet(panel / "raw_dollar_volume.parquet")
    if not prices.index.equals(volume.index) or set(prices.columns) != set(
        volume.columns
    ):
        raise DataBlocked("complete aligned raw-volume panel required")
    volume = volume.reindex(columns=prices.columns)
    if not np.isfinite(volume.to_numpy()).all() or (volume < 0).any().any():
        raise DataBlocked("invalid raw dollar volume")
    evidence = [
        evidence_file(panel / "total_return_panel.parquet"),
        evidence_file(panel / "raw_dollar_volume.parquet"),
        evidence_file(comparisons / "manifest.json"),
        evidence_file(comparisons / "validation.json"),
        evidence_file(protocol),
    ]
    if (
        json.loads((comparisons / "manifest.json").read_text()).get("status")
        != "complete"
    ):
        raise DataBlocked("reference comparison must finish before acceptance")
    reports = json.loads((comparisons / "validation.json").read_text())
    if len({row["symbol"] for row in reports}) != len(reports):
        raise DataBlocked("duplicate comparison identities")
    by_symbol = {row["symbol"]: row for row in reports}
    issues = []
    for symbol in prices.columns:
        row = by_symbol.get(symbol)
        if row is None or row.get("status") != "compared":
            issues.append(
                {"symbol": symbol, "reason": "independent comparison unavailable"}
            )
        elif (
            row["missing_reference_sessions"]
            or row["action_ratio_mismatches_above_1bp"]
        ):
            issues.append(
                {
                    "symbol": symbol,
                    "reason": "unresolved action/coverage conflict",
                    "action_conflicts": row["action_ratio_mismatches_above_1bp"],
                    "missing_reference_sessions": row["missing_reference_sessions"],
                }
            )
        if row is None or row.get("status") != "compared":
            continue
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.^=-]{0,29}", symbol) is None:
            raise DataBlocked("unsafe comparison identity")
        path = comparisons / f"{symbol}-comparison.parquet"
        if not path.is_file():
            issues.append(
                {
                    "symbol": symbol,
                    "reason": "per-session comparison evidence unavailable",
                }
            )
            continue
        compared = pd.read_parquet(path)
        evidence.append(evidence_file(path))
        if not compared.index.is_unique or not prices.index.isin(compared.index).all():
            issues.append(
                {
                    "symbol": symbol,
                    "reason": "comparison calendar does not cover the exact panel",
                }
            )
            continue
        aligned = compared.reindex(prices.index)
        gross_field = (
            "reference_forward_gross"
            if study_role == ROLES[2]
            else "total_gross_return"
        )
        if not {gross_field, "close", "volume"}.issubset(aligned.columns):
            raise DataBlocked("comparison schema lacks return or liquidity evidence")
        actual = prices[symbol].pct_change(fill_method=None).iloc[1:].to_numpy() + 1
        expected = aligned[gross_field].iloc[1:].to_numpy(dtype=float)
        expected_volume = aligned.close.to_numpy(dtype=float) * aligned.volume.to_numpy(
            dtype=float
        )
        if (
            not np.isfinite(expected).all()
            or (expected <= 0).any()
            or not np.allclose(actual, expected, atol=1e-10, rtol=1e-10)
        ):
            issues.append(
                {
                    "symbol": symbol,
                    "reason": "panel returns differ from bound comparison evidence",
                }
            )
        if not np.isfinite(expected_volume).all() or not np.allclose(
            volume[symbol].to_numpy(), expected_volume, atol=1e-6, rtol=1e-10
        ):
            issues.append(
                {
                    "symbol": symbol,
                    "reason": "liquidity panel differs from source evidence",
                }
            )
    status = "blocked" if issues else "conditional_exploratory"
    plan = {
        "schema_version": 2,
        "scope": "data acceptance, no strategy performance evaluated",
        "protocol_sha256": digest_file(protocol),
        "evidence": evidence,
        "symbols": list(prices.columns),
        "sessions": len(prices),
        "panel_sha256": digest_file(panel / "total_return_panel.parquet"),
        "comparison_manifest_sha256": digest_file(comparisons / "manifest.json"),
        "comparison_results_sha256": digest_file(comparisons / "validation.json"),
        "study_role": study_role,
    }
    with experiment_record(output, plan):
        (output / "acceptance.json").write_text(
            json.dumps(
                {
                    **plan,
                    "status": status,
                    "issues": issues,
                    "limitations": "revised-source agreement is not authentication; isolated price differences retained, no PIT/borrow/licence certification",
                },
                indent=2,
            )
            + "\n"
        )
        if issues:
            rows = [
                {
                    "phase": phase,
                    "trade_bps": cost,
                    "strategy": spec.kind,
                    "status": "blocked_before_performance",
                    "reason": "selected cohort has unresolved corporate-action/reference conflicts; no removal or replacement",
                }
                for phase in ("development", "holdout", "full")
                for cost in (0, 5, 20)
                for spec in strategies()
            ]
            pd.DataFrame(rows).to_csv(output / "blocked-runs.csv", index=False)


def require_acceptance(
    panel: Path,
    receipt: Path,
    *,
    protocol: Path | None = None,
    allowed_roles: tuple[str, ...] = ROLES,
) -> dict[str, object]:
    """Recheck parents, liquidity, protocol and scope before any strategy evaluation.

    Receipts are local integrity controls, not signed market-data attestations.
    Version-one receipts require explicit revalidation; they are never upgraded
    merely by changing their status or adding a version number.
    """
    record = json.loads(receipt.read_text())
    if (
        record.get("schema_version") != 2
        or record.get("status") != "conditional_exploratory"
        or record.get("issues") != []
    ):
        raise DataBlocked(
            "empirical acceptance blocked/legacy; do not evaluate the holdout"
        )
    if record.get("study_role") not in allowed_roles or record.get(
        "panel_sha256"
    ) != digest_file(panel / "total_return_panel.parquet"):
        raise DataBlocked(
            "empirical acceptance role or panel mismatch; do not evaluate the holdout"
        )
    if protocol is not None and record.get("protocol_sha256") != digest_file(protocol):
        raise DataBlocked("frozen protocol differs from acceptance")
    evidence = record.get("evidence")
    if not isinstance(evidence, list) or len(evidence) < 6:
        raise DataBlocked("bound parent evidence required")
    for item in evidence:
        try:
            if digest_file(Path(item["path"])) != item["sha256"]:
                raise DataBlocked("acceptance parent evidence changed")
        except OSError as exc:
            raise DataBlocked("acceptance parent evidence unavailable") from exc
    volume_path = (panel / "raw_dollar_volume.parquet").resolve()
    if not any(
        Path(item["path"]) == volume_path and item["sha256"] == digest_file(volume_path)
        for item in evidence
    ):
        raise DataBlocked("volume panel is not bound to acceptance")
    return record


def main() -> None:
    """Bind panel and comparison evidence to the requested role and protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument(
        "--study-role",
        required=True,
        choices=[
            "primary_conditional_cohort",
            "vendor_sensitivity_source",
            "vendor_sensitivity_reference",
        ],
    )
    args = parser.parse_args()
    assess(
        args.panel,
        args.comparisons,
        args.output,
        study_role=args.study_role,
        protocol=args.protocol,
    )


if __name__ == "__main__":
    main()
