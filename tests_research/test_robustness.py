"""Frozen-output diagnostics, archive identity and complete reporting contracts."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from trade_hub.research import robustness


def test_robustness_reports_every_predeclared_sensitivity(tmp_path, monkeypatch):
    study = tmp_path / "study"
    study.mkdir()
    data = b"artificial-factor-archive"
    archive = tmp_path / "factors.zip"
    archive.write_bytes(data)
    (study / "manifest.json").write_text(
        json.dumps(
            {"data": {"factor_archive": {"sha256": hashlib.sha256(data).hexdigest()}}}
        )
    )
    dates = pd.bdate_range("2020-01-01", periods=80)
    rng = np.random.default_rng(7)
    factors = pd.DataFrame(
        rng.normal(0, 0.01, (80, 4)),
        index=dates,
        columns=["Mkt-RF", "SMB", "HML", "RF"],
    )
    monkeypatch.setattr(robustness, "parse_factors", lambda _: factors)
    rows = []
    for name in ["momentum", "fip_combined", "fip_momentum"]:
        path = study / "holdout" / "cost_5bps" / name
        path.mkdir(parents=True)
        pd.Series(rng.normal(0, 0.01, 80), index=dates, name="return").to_csv(
            path / "daily.csv", index_label="date"
        )
        rows.append({"phase": "holdout", "strategy": name, "trade_bps": 5})
    pd.DataFrame(rows).to_csv(study / "summary.csv", index=False)
    out = tmp_path / "diagnostics"
    robustness.run_diagnostics(study, archive, out)
    contrasts = pd.read_csv(out / "fip_dependence.csv")
    assert len(contrasts) == 8 and set(contrasts.block) == {5, 10, 21, 63}
    assert (contrasts.p_holm_all_contrasts_and_blocks >= contrasts.p_positive).all()
    assert len(pd.read_csv(out / "factor_sensitivity.csv")) == 9
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete" and len(manifest["daily_input_sha256"]) == 3
    archive.write_bytes(b"a different vintage")
    with pytest.raises(ValueError, match="differs"):
        robustness.run_diagnostics(study, archive, tmp_path / "wrong")
