"""Strict parser checks using constructed ZIP fixtures; no external downloads in tests."""

import io
import zipfile

import pandas as pd
import pytest

from trade_hub.research.industry_study import parse_archive


def archive(text):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("12_Industry_Portfolios_daily.csv", text)
    return out.getvalue()


def fixture(value="1.0"):
    header = "," + ",".join(f"IND{i}" for i in range(12))
    row = "," + ",".join([value] * 12)
    return (
        f"Header\n  Average Value Weighted Returns -- Daily\n{header}\n20000103{row}\n20000104{row}\n\n  Average Equal Weighted Returns -- Daily\n{header}\n20000103"
        + ",99" * 12
    )


def test_returns_units_and_value_weighted_block():
    result = parse_archive(archive(fixture()), "2000-01-01", "2000-01-04")
    assert result.shape == (2, 12)
    assert result.index[0] == pd.Timestamp("2000-01-03")
    assert result.iloc[0, 0] == 0.01


@pytest.mark.parametrize("value", ["-99.99", "-999", "nan", "-100"])
def test_sentinel_and_invalid_returns_are_not_filled(value):
    with pytest.raises(ValueError):
        parse_archive(archive(fixture(value)), "2000-01-01", "2000-01-04")


def test_reject_uncovered_period():
    with pytest.raises(ValueError, match="cover"):
        parse_archive(archive(fixture()), "1990-01-01", "2000-01-04")


def test_factor_archive_units_and_labels():
    from trade_hub.research.industry_study import parse_factors

    raw = archive(
        "Header\n,Mkt-RF,SMB,HML,RF\n20000103,1,-2,3,.02\n20000104,2,3,4,.02\n"
    )
    f = parse_factors(raw, "2000-01-01", "2000-01-04")
    assert list(f.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert f.iloc[0].tolist() == pytest.approx([0.01, -0.02, 0.03, 0.0002])
