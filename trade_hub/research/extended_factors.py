"""Post-hoc daily factor attribution for the frozen industry study.

FF5 and momentum controls describe risk exposures, not causal effects or
independently confirmed alpha. Original strategy paths are never rerun.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .__main__ import strategies
from .industry_study import FIRST, LAST
from .provenance import experiment_record

MAX_ARCHIVE_BYTES = 20_000_000
THREE = ("Mkt-RF", "SMB", "HML")
FIVE = (*THREE, "RMW", "CMA")
ORIGINAL_FF3 = tuple(f"FF3_{column}" for column in THREE)
MODELS = {
    "ff3_original": ORIGINAL_FF3,
    "ff3_ff5_subset": THREE,
    "ff5": FIVE,
    "ff5_mom": (*FIVE, "Mom"),
}
PHASES = ("development", "holdout")
COSTS = (0.0, 5.0, 20.0)
CONTRASTS = ("fip_combined", "fip_momentum")


def parse_daily_french(
    raw: bytes, names: tuple[str, ...], start: str = FIRST, end: str = LAST
) -> pd.DataFrame:
    """Extract one original daily percentage-return block with no date imputation.

    Reject monthly headings, incomplete periods, malformed rows and French
    sentinel values. ZIP members are read into memory, never extracted to disk.
    """
    if not raw or len(raw) > MAX_ARCHIVE_BYTES:
        raise ValueError("invalid factor ZIP size")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [
            item
            for item in archive.infolist()
            if not item.is_dir() and item.filename.lower().endswith(".csv")
        ]
        if len(members) != 1 or members[0].file_size > MAX_ARCHIVE_BYTES:
            raise ValueError("expected one bounded factor CSV")
        lines = archive.read(members[0]).decode("utf-8-sig").splitlines()
    heading = next(
        (
            i
            for i, line in enumerate(lines)
            if [s.strip() for s in next(csv.reader([line]), [])] == ["", *names]
        ),
        None,
    )
    if heading is None:
        raise ValueError("unexpected factor columns")
    rows: list[list[str | float]] = []
    for line in lines[heading + 1 :]:
        record = next(csv.reader([line]), [])
        if not record or len(record[0].strip()) != 8 or not record[0].strip().isdigit():
            if rows:
                break
            continue
        if len(record) != len(names) + 1:
            raise ValueError("malformed daily factor row")
        rows.append([record[0].strip(), *(float(s) for s in record[1:])])
    if not rows:
        raise ValueError("no daily observations")
    result = pd.DataFrame(rows, columns=["date", *names]).set_index("date")
    result.index = pd.to_datetime(result.index, format="%Y%m%d", errors="raise")
    if (
        not result.index.is_unique
        or not result.index.is_monotonic_increasing
        or result.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7)
        or result.index[-1] < pd.Timestamp(end) - pd.Timedelta(days=7)
    ):
        raise ValueError("missing date coverage or duplicate dates")
    result = result.loc[
        (result.index >= pd.Timestamp(start)) & (result.index <= pd.Timestamp(end))
    ].astype(float)
    if (
        result.empty
        or result.isin([-99.99, -999]).any().any()
        or not np.isfinite(result.to_numpy()).all()
    ):
        raise ValueError("invalid or missing factor values")
    return result / 100


def load_controls(
    three_archive: bytes,
    five_archive: bytes,
    momentum_archive: bytes,
    start: str = FIRST,
    end: str = LAST,
) -> pd.DataFrame:
    """Keep conventional FF3 distinct from the three-factor FF5 subset.

    In French data, FF5 SMB averages size spreads across three sorts, whereas
    conventional FF3 SMB uses the size/book-to-market sort. Even the risk-free
    references are retained separately to permit vintage differences.
    """
    three = parse_daily_french(three_archive, (*THREE, "RF"), start, end)
    five = parse_daily_french(five_archive, (*FIVE, "RF"), start, end)
    momentum = parse_daily_french(momentum_archive, ("Mom",), start, end)
    if not three.index.equals(five.index) or not five.index.equals(momentum.index):
        raise ValueError("traditional FF3, FF5 and momentum calendars differ")
    five["Mom"] = momentum["Mom"]
    for name in THREE:
        five[f"FF3_{name}"] = three[name]
    five["FF3_RF"] = three["RF"]
    return five[[*FIVE, "Mom", "RF", *ORIGINAL_FF3, "FF3_RF"]]


def attribute(
    returns: pd.Series,
    controls: pd.DataFrame,
    model: str,
    *,
    spread: bool = False,
    lags: int = 5,
    sessions: int = 252,
) -> dict[str, float | int | str]:
    """OLS with Bartlett Newey-West HAC and n/(n-k) finite-sample correction.

    For an account, regress returns minus RF; for a paired FIP-minus-momentum
    spread, RF cancels and is NOT subtracted a second time. All observation
    dates must match exactly; no inner join or missing-value imputation.
    """
    if model not in MODELS:
        raise ValueError("unknown predeclared factor model")
    names = MODELS[model]
    rf_name = "FF3_RF" if model == "ff3_original" else "RF"
    if (
        not isinstance(returns.index, pd.DatetimeIndex)
        or not returns.index.equals(controls.index)
        or not returns.index.is_unique
        or not returns.index.is_monotonic_increasing
        or not set((*names, rf_name)).issubset(controls.columns)
        or type(lags) is not int
        or type(sessions) is not int
        or lags < 0
        or sessions < 1
        or len(returns) < max(30, 2 * (len(names) + 1))
        or lags >= len(returns)
    ):
        raise ValueError("invalid attribution inputs or calendar")
    x = np.column_stack(
        (np.ones(len(returns)), controls[list(names)].to_numpy(dtype=float))
    )
    y = returns.to_numpy(dtype=float)
    if not spread:
        y = y - controls[rf_name].to_numpy(dtype=float)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.linalg.matrix_rank(x) != x.shape[1]
    ):
        raise ValueError("nonfinite or rank-deficient attribution data")
    q, r = np.linalg.qr(x, mode="reduced")
    beta = np.linalg.solve(r, q.T @ y)
    residual = y - x @ beta
    scores = np.linalg.solve(r, q.T).T * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    variance = meat * len(y) / (len(y) - x.shape[1])
    se = float(np.sqrt(max(0.0, variance[0, 0])))
    total = float(np.square(y - y.mean()).sum())
    result: dict[str, float | int | str] = {
        "model": model,
        "factor_source": (
            "original_ff3_archive" if model == "ff3_original" else "ff5_family"
        ),
        "estimand": "paired_spread" if spread else "account_excess_rf",
        "nobs": len(y),
        "hac_lags": lags,
        "annual_alpha": float(beta[0] * sessions),
        "annual_alpha_se_hac": se * sessions,
        "alpha_t_hac": float(beta[0] / se) if se > 1e-15 else float("nan"),
        "r_squared": 1 - float(residual @ residual) / total if total else float("nan"),
    }
    result.update(
        {
            f"beta_{name.replace('-', '_')}": float(beta[i + 1])
            for i, name in enumerate(names)
        }
    )
    return result


def run_attribution(
    study: Path,
    three_archive: Path,
    five_archive: Path,
    momentum_archive: Path,
    output: Path,
) -> None:
    """Add exploratory controls to ALL existing frozen study accounts and contrasts.

    Requires all 14 strategy specifications, 3 costs and 2 phases. No strategy
    is rerun, no sample is selected, and original evidence remains unchanged.
    """
    original = json.loads((study / "manifest.json").read_text())
    if (
        original.get("status") != "complete"
        or original.get("data", {}).get("kind")
        != "historical_industry_research_portfolios"
    ):
        raise ValueError("require completed original industry experiment")
    summary = pd.read_csv(study / "summary.csv")
    if not {"phase", "trade_bps", "strategy"}.issubset(summary.columns):
        raise ValueError("invalid study summary")
    expected: set[tuple[str, float, str]] = {
        (phase, cost, item.kind)
        for phase in PHASES
        for cost in COSTS
        for item in strategies()
    }
    actual = [
        (str(row.phase), float(str(row.trade_bps)), str(row.strategy))
        for row in summary.itertuples(index=False)
    ]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("study accounts incomplete, duplicated or replaced")
    three_raw = three_archive.read_bytes()
    five_raw = five_archive.read_bytes()
    momentum_raw = momentum_archive.read_bytes()
    original_digest = original.get("data", {}).get("factor_archive", {}).get("sha256")
    if not isinstance(original_digest, str) or len(original_digest) != 64:
        raise ValueError("original study has no bound FF3 archive identity")
    if hashlib.sha256(three_raw).hexdigest() != original_digest:
        raise ValueError("traditional FF3 ZIP differs from the original study")
    controls = load_controls(three_raw, five_raw, momentum_raw)
    accounts: dict[tuple[str, float, str], pd.Series] = {}
    hashes: dict[str, str] = {}
    for phase, cost, name in sorted(expected):
        relative = Path(phase) / f"cost_{cost:g}bps" / name / "daily.csv"
        path = study / relative
        raw = path.read_bytes()
        hashes[relative.as_posix()] = hashlib.sha256(raw).hexdigest()
        account_frame = pd.read_csv(path, index_col="date", parse_dates=True)
        if "return" not in account_frame:
            raise ValueError("account has no daily return")
        returns = account_frame["return"].astype(float)
        if (
            not isinstance(returns.index, pd.DatetimeIndex)
            or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing
            or not returns.index.isin(controls.index).all()
            or not np.isfinite(returns.to_numpy()).all()
        ):
            raise ValueError("invalid or unmatched account returns")
        accounts[(phase, cost, name)] = returns
    plan: dict[str, object] = {
        "scope": "post-hoc exploratory diagnostics of previously used industry data",
        "new_confirmation_sample": False,
        "models": {k: list(v) for k, v in MODELS.items()},
        "contrasts": list(CONTRASTS),
        "study_manifest_sha256": hashlib.sha256(
            (study / "manifest.json").read_bytes()
        ).hexdigest(),
        "original_ff3_archive_sha256": hashlib.sha256(three_raw).hexdigest(),
        "five_factor_archive_sha256": hashlib.sha256(five_raw).hexdigest(),
        "momentum_archive_sha256": hashlib.sha256(momentum_raw).hexdigest(),
        "daily_input_sha256": hashes,
        "factor_calendar_start": str(controls.index[0].date()),
        "factor_calendar_end": str(controls.index[-1].date()),
    }
    with experiment_record(output, plan):
        rows: list[dict[str, object]] = []
        for (phase, cost, name), account_returns in sorted(accounts.items()):
            aligned = controls.loc[account_returns.index]
            common: dict[str, object] = {
                "phase": phase,
                "trade_bps": cost,
                "strategy": name,
            }
            for model in MODELS:
                rows.append({**common, **attribute(account_returns, aligned, model)})
            if name in CONTRASTS:
                benchmark = accounts[(phase, cost, "momentum")]
                if not account_returns.index.equals(benchmark.index):
                    raise ValueError("paired strategies use different sessions")
                rows.append(
                    {
                        **common,
                        "comparator": "momentum",
                        **attribute(
                            account_returns - benchmark,
                            aligned,
                            "ff5_mom",
                            spread=True,
                        ),
                    }
                )
        pd.DataFrame(rows).to_csv(output / "factor_attribution.csv", index=False)


def main() -> None:
    """Run source-separated FF3/FF5/Mom controls without strategy reruns."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--three-archive", type=Path, required=True)
    parser.add_argument("--five-archive", type=Path, required=True)
    parser.add_argument("--momentum-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_attribution(
        args.study,
        args.three_archive,
        args.five_archive,
        args.momentum_archive,
        args.output,
    )
    print("Completed post-hoc attribution; not independent confirmation.")


if __name__ == "__main__":
    main()
