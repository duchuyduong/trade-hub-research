"""Crash recovery and cross-model target checks without market connections."""

import json
import sqlite3
import sys
from contextlib import closing
from datetime import UTC

import pytest

from trade_hub.research.__main__ import strategies, synthetic_prices
from trade_hub.research.engine import target_weights
from trade_hub.trading.__main__ import demo, main
from trade_hub.trading.paper import Journal
from trade_hub.trading.strategy import decide


@pytest.mark.parametrize("spec", strategies(), ids=lambda s: s.kind)
def test_signal_bridge(spec):
    p = synthetic_prices().iloc[:300]
    at = p.index[-1].to_pydatetime().replace(tzinfo=UTC)
    assert decide(p, at, spec).weights == pytest.approx(
        target_weights(p, spec).to_dict()
    )
    with pytest.raises(ValueError):
        decide(p.iloc[:-1], at, spec)


def test_restart_in_middle_of_partial_fill(tmp_path):
    commands = demo()
    path = tmp_path / "local.db"
    j = Journal(path)
    first = j.run(commands[:5])
    assert first[-1]["events"][0]["state"] == "partial"
    second = Journal(path).run(commands)
    assert second[5]["events"][0]["state"] == "filled"
    assert second == Journal(tmp_path / "control.db").run(commands) == j.run([])
    assert second[3]["target"] == {"X": 1, "Y": 0}
    assert second[4]["balance"]["cash"] == pytest.approx(10000 - 1030 * 1.0005)
    with pytest.raises(ValueError):
        j.run([("new", dict(op="kill")), ("init", dict(op="start", cash=1))])
    assert j.run([]) == second
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE ledger SET receipt='{}' WHERE id='session-3'")
    with pytest.raises(ValueError, match="replay"):
        j.run([])


def test_operational_recovery(tmp_path):
    j = Journal(tmp_path / "paper.sqlite")
    with pytest.raises(FileNotFoundError):
        j.run([])
    j.run(demo()[:2])

    def send(identity, op, **args):
        return j.run([(identity, dict(op=op, **args))])[-1]

    assert send("bad", "frame", quotes={})["error"]
    with pytest.raises(ValueError):
        send("resume", "resume")
    j.run(demo()[2:3])
    send("connect", "resume")
    assert send("s", "submit", order=dict(key="a", asset="X", quantity=1))["working"]
    send("rr", "replace", **{"order": dict(key="b", asset="Y", quantity=1), "key": "a"})
    assert send("c", "cancel", key="b")["events"][0]["state"] == "cancelled"
    assert not send("r", "reconcile", positions={}, cash=1, open=[])["reconciled"]
    assert send("r2", "reconcile", positions={"X": 0, "Y": 0}, cash=10000, open=[])[
        "reconciled"
    ]
    assert not send("resume", "resume")["paused"]
    assert send("kill", "kill")["killed"]
    with pytest.raises(ValueError):
        send("again", "resume")


def test_paper_cli(tmp_path, monkeypatch, capsys):
    def run(action, *args):
        monkeypatch.setattr(
            sys, "argv", ["paper", action, str(tmp_path / "db"), *map(str, args)]
        )
        main()
        return json.loads(capsys.readouterr().out)

    a = run("demo")
    assert a == run("inspect") == run("replay", "--output", tmp_path / "report")
    assert (
        json.loads((tmp_path / "report/manifest.json").read_text())["digest"]
        == a["digest"]
    )
    assert run("stop", "--id", "end")["paused"]
    f = tmp_path / "messages"
    f.write_text(json.dumps([dict(id="reset", command=dict(op="resume"))]))
    assert not run("apply", "--input", f)["paused"]
    with pytest.raises(SystemExit):
        run("demo")
    with pytest.raises(SystemExit):
        run("apply")
    with pytest.raises(SystemExit):
        run("kill")


@pytest.mark.parametrize("proxy", ["sta", "snoa"])
def test_journal_filing_bridge(proxy, tmp_path):
    commands = demo()[:4]
    filings = []
    for s in ("X", "Y"):
        for year in (2021, 2022):
            filings.append(
                dict(
                    security_id=s,
                    fiscal_end=f"{year}-12-31",
                    available_at=f"{year + 1}-02-01T00:00:00Z",
                    total_assets=100,
                    total_liabilities=50,
                    current_assets=50 + (10 if s == "Y" and year == 2022 else 0),
                    current_liabilities=20,
                    cash_and_short_investments=10,
                    current_debt=1,
                    tax_payable=1,
                    total_debt=10 if s == "Y" else 5,
                    depreciation=1,
                )
            )
    commands[0][1].update(proxy=proxy, filings=filings)
    reports = Journal(tmp_path / "filings.db").run(commands)
    assert reports[2]["target"] == {"X": 0.5, "Y": -0.5}
    assert any(e["reason"] == "borrow" for e in reports[2]["events"])
