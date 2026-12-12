"""Independent rejection tests for empirical receipts, parent data and role binding."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from quality_fixtures import comparison_fixture

from trade_hub.data.corporate_actions import reconstruct_track
from trade_hub.research.__main__ import synthetic_prices
from trade_hub.research.equity import study
from trade_hub.research.equity.acceptance import assess, require_acceptance
from trade_hub.research.equity.dataset import DataBlocked


def quality_case(root: Path) -> tuple[Path, Path, Path]:
    prices = synthetic_prices().iloc[:20, :2]
    volume = prices * 100000
    prices.to_parquet(root / "total_return_panel.parquet")
    volume.to_parquet(root / "raw_dollar_volume.parquet")
    comparisons = comparison_fixture(root, prices, volume)
    protocol = root / "protocol.md"
    protocol.write_text("artificial quality fixture, not an empirical protocol")
    assess(
        root,
        comparisons,
        root / "quality",
        study_role="vendor_sensitivity_source",
        protocol=protocol,
    )
    return root / "quality" / "acceptance.json", protocol, comparisons


@pytest.mark.parametrize(
    "changed",
    ["report", "parent", "per_session", "volume", "protocol", "missing_parent"],
)
def test_receipt_rejects_changed_or_missing_parent_evidence(tmp_path, changed):
    receipt, protocol, comparisons = quality_case(tmp_path)
    paths = {
        "report": comparisons / "validation.json",
        "parent": comparisons / "manifest.json",
        "per_session": comparisons / "S00-comparison.parquet",
        "volume": tmp_path / "raw_dollar_volume.parquet",
        "protocol": protocol,
        "missing_parent": comparisons / "manifest.json",
    }
    if changed == "missing_parent":
        paths[changed].unlink()
    else:
        with paths[changed].open("ab") as stream:
            stream.write(b"modified")
    with pytest.raises(DataBlocked):
        require_acceptance(tmp_path, receipt, protocol=protocol)


def test_receipt_role_cannot_be_used_as_primary_or_with_unfrozen_periods(tmp_path):
    receipt, protocol, _ = quality_case(tmp_path)
    with pytest.raises(DataBlocked, match="role"):
        study.run_study(
            tmp_path,
            tmp_path / "never_read.zip",
            tmp_path / "no_primary",
            protocol,
            receipt,
        )
    assert not (tmp_path / "no_primary").exists()
    with pytest.raises(ValueError, match="frozen"):
        study.run_study(
            tmp_path,
            tmp_path / "never_read.zip",
            tmp_path / "no_retuning",
            protocol,
            receipt,
            periods=(("holdout", "2020-01-01", "2020-12-31"),),
        )
    assert not (tmp_path / "no_retuning").exists()


def test_legacy_status_or_edited_blocked_receipt_is_not_an_upgrade(tmp_path):
    receipt, protocol, _ = quality_case(tmp_path)
    data = json.loads(receipt.read_text())
    data["schema_version"] = 1
    receipt.write_text(json.dumps(data))
    with pytest.raises(DataBlocked, match="legacy"):
        require_acceptance(tmp_path, receipt, protocol=protocol)
    data["schema_version"] = 2
    data["issues"] = [{"reason": "unresolved actions"}]
    receipt.write_text(json.dumps(data))
    with pytest.raises(DataBlocked):
        require_acceptance(tmp_path, receipt, protocol=protocol)


def test_assessment_detects_wrong_panel_same_ticker_and_wrong_liquidity(tmp_path):
    _, protocol, comparisons = quality_case(tmp_path)
    path = tmp_path / "total_return_panel.parquet"
    prices = pd.read_parquet(path)
    prices.iloc[3, 0] *= 1.1
    prices.to_parquet(path)
    volume_path = tmp_path / "raw_dollar_volume.parquet"
    volume = pd.read_parquet(volume_path)
    volume.iloc[4, 1] *= 2
    volume.to_parquet(volume_path)
    assess(
        tmp_path,
        comparisons,
        tmp_path / "mismatch",
        study_role="vendor_sensitivity_source",
        protocol=protocol,
    )
    result = json.loads((tmp_path / "mismatch" / "acceptance.json").read_text())
    assert result["status"] == "blocked"
    assert {x["reason"] for x in result["issues"]} == {
        "panel returns differ from bound comparison evidence",
        "liquidity panel differs from source evidence",
    }
    assert len(pd.read_csv(tmp_path / "mismatch" / "blocked-runs.csv")) == 126


def test_raw_track_does_not_accept_a_null_security_identity():
    dates = pd.bdate_range("2020-01-01", periods=2)
    raw = pd.DataFrame(
        {
            "symbol": ["A", None],
            "fiscal_date_ending": dates,
            "close": [100.0, 101.0],
            "dividend_amount": [0.0, 0.0],
            "split_coefficient": [1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="symbol"):
        reconstruct_track(raw, dates)
