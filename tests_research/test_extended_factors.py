"""Independent FF3/FF5/Mom attribution oracles and fail-closed source fixtures."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

from trade_hub.research import extended_factors as extension
from trade_hub.research.__main__ import strategies
from trade_hub.research.extended_factors import (
    FIVE,
    ORIGINAL_FF3,
    THREE,
    attribute,
    load_controls,
    parse_daily_french,
    run_attribution,
)


def zipped(names: tuple[str, ...], frame: pd.DataFrame) -> bytes:
    """Make a minimal French-shaped daily archive; raw source bytes stay local."""
    contents = [
        "Constructed fixture; NOT Kenneth French data",
        "," + ",".join(names),
    ]
    for date, row in frame.iterrows():
        contents.append(
            str(date.strftime("%Y%m%d"))
            + ","
            + ",".join(str(float(value) * 100) for value in row)
        )
    contents.append("Annual Factors: January-December")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("factor_daily.csv", "\n".join(contents))
    return stream.getvalue()


def sample(n: int = 160) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(20261212)
    index = pd.bdate_range("2020-01-01", periods=n)
    factors = pd.DataFrame(
        rng.normal(0, 0.01, (n, 6)),
        index=index,
        columns=[*FIVE, "Mom"],
    )
    factors["RF"] = np.linspace(0.00005, 0.00015, n)
    # Traditional French FF3 SMB is NOT the FF5 SMB construction.
    factors["FF3_Mkt-RF"] = factors["Mkt-RF"]
    factors["FF3_SMB"] = factors["SMB"] + 0.002 * np.sin(np.arange(n))
    factors["FF3_HML"] = factors["HML"]
    factors["FF3_RF"] = factors["RF"] + 1e-6 * np.cos(np.arange(n))
    noise = rng.normal(0, 0.002, n)
    returns = pd.Series(
        0.00024
        + factors[[*FIVE, "Mom"]].to_numpy()
        @ np.array([0.8, 0.1, -0.2, 0.25, 0.17, 0.65])
        + factors["RF"].to_numpy()
        + noise,
        index=index,
    )
    return factors, returns


def test_parse_french_daily_and_alignment():
    factors, _ = sample()
    t = zipped((*THREE, "RF"), factors[[*ORIGINAL_FF3, "FF3_RF"]])
    f = zipped((*FIVE, "RF"), factors[[*FIVE, "RF"]])
    m = zipped(("Mom",), factors[["Mom"]])
    start, end = str(factors.index[0].date()), str(factors.index[-1].date())
    parsed = load_controls(t, f, m, start, end)
    pd.testing.assert_frame_equal(
        parsed,
        factors.rename_axis("date"),
        check_exact=False,
        check_freq=False,
        atol=1e-14,
    )
    other = factors.iloc[:-1]
    with pytest.raises(ValueError, match="calendars differ"):
        load_controls(t, f, zipped(("Mom",), other[["Mom"]]), start, end)
    assert not parsed["SMB"].equals(parsed["FF3_SMB"])


@pytest.mark.parametrize("value", [-99.99, -999, float("nan")])
def test_reject_invalid_factor_observations(value):
    factors, _ = sample()
    altered = factors[[*FIVE, "RF"]].copy()
    altered.iloc[6, 1] = value / 100
    raw = zipped((*FIVE, "RF"), altered)
    with pytest.raises(ValueError, match="invalid or missing"):
        parse_daily_french(
            raw,
            (*FIVE, "RF"),
            str(factors.index[0].date()),
            str(factors.index[-1].date()),
        )


def test_reject_wrong_factor_schema_and_malformed_zip():
    factors, _ = sample()
    raw = zipped(("Mom",), factors[["Mom"]])
    with pytest.raises(ValueError, match="columns"):
        parse_daily_french(raw, (*FIVE, "RF"), "2020-01-01", "2020-08-31")
    with pytest.raises(zipfile.BadZipFile):
        parse_daily_french(b"not-a-zip", ("Mom",))


@pytest.mark.parametrize("model", list(extension.MODELS))
@pytest.mark.parametrize("spread", [False, True])
def test_factor_attribution_against_statsmodels(model, spread):
    f, raw_returns = sample()
    result = attribute(raw_returns, f, model, spread=spread, lags=5)
    columns = extension.MODELS[model]
    x = sm.add_constant(f[list(columns)].to_numpy())
    y = raw_returns.to_numpy()
    if not spread:
        y = y - f["FF3_RF" if model == "ff3_original" else "RF"].to_numpy()
    reference = sm.OLS(y, x).fit()
    covariance = cov_hac(reference, nlags=5, use_correction=True)
    assert result["nobs"] == len(f)
    assert result["annual_alpha"] == pytest.approx(reference.params[0] * 252, abs=1e-10)
    assert result["annual_alpha_se_hac"] == pytest.approx(
        np.sqrt(covariance[0, 0]) * 252, abs=1e-10
    )
    assert result["alpha_t_hac"] == pytest.approx(
        reference.params[0] / np.sqrt(covariance[0, 0]), abs=1e-9
    )
    for i, name in enumerate(columns):
        assert result[f"beta_{name.replace('-', '_')}"] == pytest.approx(
            reference.params[i + 1], abs=1e-10
        )


def test_reject_misalignment_rank_deficiency_and_nans():
    f, r = sample()
    with pytest.raises(ValueError, match="calendar"):
        attribute(r.iloc[:-1], f, "ff5_mom")
    with pytest.raises(ValueError, match="rank"):
        attribute(r, f.assign(Mom=f["HML"]), "ff5_mom")
    with pytest.raises(ValueError, match="nonfinite"):
        attribute(r, f.assign(RF=float("nan")), "ff5")
    with pytest.raises(ValueError, match="unknown"):
        attribute(r, f, "not-a-factor-model")


def write_experiment(
    study: Path, factors: pd.DataFrame, response: pd.Series, ff3_digest: str
) -> None:
    study.mkdir()
    (study / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "data": {
                    "kind": "historical_industry_research_portfolios",
                    "factor_archive": {"sha256": ff3_digest},
                },
            }
        )
    )
    rows = []
    for phase in extension.PHASES:
        for cost in extension.COSTS:
            for item in strategies():
                rows.append(
                    {
                        "phase": phase,
                        "trade_bps": cost,
                        "strategy": item.kind,
                    }
                )
                path = study / phase / f"cost_{cost:g}bps" / item.kind
                path.mkdir(parents=True)
                delta = 0.00001 if item.kind in extension.CONTRASTS else 0
                (response + delta).rename("return").to_csv(
                    path / "daily.csv", index_label="date"
                )
    pd.DataFrame(rows).to_csv(study / "summary.csv", index=False)


def test_complete_frozen_runner_and_no_selection(tmp_path: Path, monkeypatch):
    factors, response = sample(75)
    study = tmp_path / "study"
    three = tmp_path / "three.zip"
    five = tmp_path / "five.zip"
    mom = tmp_path / "mom.zip"
    three.write_bytes(b"offline-traditional-ff3-fixture")
    five.write_bytes(b"offline-five-fixture")
    mom.write_bytes(b"offline-momentum-fixture")
    write_experiment(
        study, factors, response, hashlib.sha256(three.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        extension, "load_controls", lambda _three, _five, _mom: factors
    )
    output = tmp_path / "post-hoc"
    run_attribution(study, three, five, mom, output)
    report = pd.read_csv(output / "factor_attribution.csv")
    assert len(report) == 84 * 4 + 12
    assert (report.estimand == "paired_spread").sum() == 12
    assert set(report.model) == set(extension.MODELS)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["new_confirmation_sample"] is False
    assert manifest["status"] == "complete"
    assert len(manifest["daily_input_sha256"]) == 84
    assert manifest["original_ff3_archive_sha256"] == hashlib.sha256(
        three.read_bytes()
    ).hexdigest()
    with pytest.raises(FileExistsError):
        run_attribution(study, three, five, mom, output)
    three.write_bytes(b"changed-factors")
    with pytest.raises(ValueError, match="differs from the original study"):
        run_attribution(study, three, five, mom, tmp_path / "wrong-ff3")
    three.write_bytes(b"offline-traditional-ff3-fixture")
    summary = pd.read_csv(study / "summary.csv").iloc[:-1]
    summary.to_csv(study / "summary.csv", index=False)
    with pytest.raises(ValueError, match="incomplete"):
        run_attribution(study, three, five, mom, tmp_path / "incomplete")
