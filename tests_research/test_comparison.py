"""Cross-process schema tests without an optional broker dependency."""

import json

import pandas as pd
import pytest

from trade_hub.research.engine import Strategy
from trade_hub.trading.comparison import export_plan, fixture


def test_fixture_target_and_identity(tmp_path):
    path = tmp_path / "plan.json"
    fixture(path)
    data = json.loads(path.read_text())
    assert data["targets"] == {"2024-01-02": {"A": 1.0}}
    assert data["bars"]["A"][1][0] == 10
    with pytest.raises(FileExistsError):
        fixture(path)


def test_plan_never_uses_future_open(tmp_path):
    levels = pd.DataFrame(
        dict(A=[10, 11, 12, 1], B=[10, 9, 8, 100]),
        index=pd.date_range("2024-01-01", periods=4),
    )
    bars = {
        s: pd.DataFrame(
            {k: levels[s] for k in ["open", "high", "low", "close", "volume"]}
        )
        for s in levels
    }
    path = tmp_path / "targets.json"
    spec = Strategy("momentum", 2, 0, 1)
    export_plan(levels, bars, spec, path)
    assert json.loads(path.read_text())["targets"] == {
        "2024-01-03": {"A": 0.5, "B": -0.5}
    }
    with pytest.raises(ValueError):
        export_plan(levels, {}, spec, path)
    with pytest.raises(ValueError):
        export_plan(levels, bars, Strategy("trend"), path)
    bars["A"].iloc[0, 1] = 1
    with pytest.raises(ValueError):
        export_plan(levels, bars, spec, path)
