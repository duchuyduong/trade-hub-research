"""Factor regression analytic coefficient and date alignment checks."""

import numpy as np
import pandas as pd
import pytest

from trade_hub.research.factor_model import factor_regression


def test_factor_regression_known_coefficients():
    rng = np.random.default_rng(5)
    f = pd.DataFrame(
        rng.normal(0, 0.01, (200, 4)),
        columns=["Mkt-RF", "SMB", "HML", "RF"],
        index=pd.bdate_range("2020-01-01", periods=200),
    )
    r = 0.0001 + 1.2 * f["Mkt-RF"] - 0.5 * f.SMB + 0.3 * f.HML + f.RF
    result = factor_regression(r, f)
    assert result["annual_alpha"] == pytest.approx(0.0252)
    assert result["market_beta"] == pytest.approx(1.2)
    assert result["size_beta"] == pytest.approx(-0.5)
    assert result["value_beta"] == pytest.approx(0.3)
    assert result["r_squared"] == pytest.approx(1)
    with pytest.raises(ValueError):
        factor_regression(r.iloc[1:], f)
