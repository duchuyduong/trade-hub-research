"""Run the standalone adapter against the exported four-session artificial case."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from run_comparison import run


def check(source: Path) -> None:
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        run(source, path / "free")
        free = json.loads((path / "free").read_text())
        if not ([r["equity"] for r in free["days"]] == [100, 100, 110, 120]):
            raise AssertionError("unexpected equity path")
        if not (free["orders"][-1]["at"].startswith("2024-01-03")):
            raise AssertionError("entry date mismatch")
        run(source, path / "partial", cash=109, clip=4)
        partial = json.loads((path / "partial").read_text())
        if not (
            [e["shares"] for e in partial["orders"] if e["status"] == "Partial"]
            == [4, 8]
        ):
            raise AssertionError("partial execution quantities differ")
        if not (partial["days"][-1]["cash"] == 1):
            raise AssertionError("cash after partial fills differs")
        run(source, path / "limit", limit=0.1)
        if not (json.loads((path / "limit").read_text())["days"][-1]["cash"] == 100):
            raise AssertionError("unmarketable limit consumed cash")
        run(source, path / "fee", cash=105, fee=0.01)
        if not (
            json.loads((path / "fee").read_text())["orders"][-1]["commission"] == 1
        ):
            raise AssertionError("commission differs")
        print("Backtrader checks passed", free["version"])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
