"""Transactional local paper journal. Replay commands, never retransmit trades."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..research.engine import Strategy
from ..research.fundamentals import Filing, FilingBook
from ..research.provenance import package_source_hash
from .contracts import Action, Order, Quote, Session
from .engine import Simulator
from .risk import Limits
from .strategy import decide, plan

Record = dict[str, Any]


def encode(message: Record) -> str:
    """Canonical JSON for local command identity and replay comparison."""
    return json.dumps(
        message,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda t: t.isoformat(),
    )


def parse_session(row: Record) -> Session:
    """Decode an explicit timestamped raw frame without inferring states."""
    quotes = {
        s: Quote(
            x["price"],
            x["volume"],
            datetime.fromisoformat(x["observed"]),
            x.get("borrow", False),
            Action(**x.get("action", {})),
        )
        for s, x in row["quotes"].items()
    }
    return Session(datetime.fromisoformat(row["close"]), quotes)


class Account:
    """State derived from one journal. Strategy inputs are forward wealth levels."""

    def __init__(self, config: Record) -> None:
        self.b = Simulator(
            config["cash"],
            Limits(**config.get("limits", {})),
            **config.get("execution", {}),
        )
        self.spec = Strategy(**config["strategy"]) if config.get("strategy") else None
        self.proxy = config.get("proxy", "")
        self.allocation = config.get("allocation", 0.9)
        if not 0 < self.allocation <= 1:
            raise ValueError("invalid allocation")
        self.filings = None
        if self.proxy:
            if (
                self.proxy not in ("sta", "snoa")
                or not self.spec
                or not config.get("filings")
            ):
                raise ValueError("missing filing inputs")
            self.filings = FilingBook(
                Filing(
                    **{
                        **r,
                        "available_at": datetime.fromisoformat(r["available_at"]),
                        "fiscal_end": date.fromisoformat(r["fiscal_end"]),
                    }
                )
                for r in config["filings"]
            )
        self.history: dict[date, dict[str, float]] = {}
        self.next_due = 0
        self.entered = False
        self.target: dict[str, float] = {}

    def _frame(self, row: Record) -> None:
        b = self.b
        prev = b.marks.copy()
        frame = parse_session(row)
        b.advance(frame)
        if not self.spec:
            return
        if set(prev) != set(b.book) or any(
            x.price is None for x in frame.quotes.values()
        ):
            self.history.clear()
            self.next_due = 0
        if not b.book or any(x.price is None for x in frame.quotes.values()):
            return
        prior = next(reversed(self.history.values())) if self.history else {}
        levels = {}
        for s, p in b.marks.items():
            a = frame.quotes[s].action
            levels[s] = (
                prior[s] * a.split * (p + a.dividend) / prev[s] if s in prior else 100.0
            )
        self.history[b.now.date()] = levels
        spec = self.spec
        required = (
            2
            if self.proxy or spec.kind == "buy_hold"
            else spec.lookback + spec.skip + 1
        )
        if (
            len(self.history) < max(required, self.next_due)
            or b.paused
            or b.killed
            or not b.reconciled
            or (self.entered and spec.kind == "buy_hold")
        ):
            return
        prices = pd.DataFrame.from_dict(self.history, orient="index")
        prices.index = pd.to_datetime(prices.index)
        target = decide(prices, b.now, spec, proxy=self.proxy, book=self.filings)
        self.target = target.weights
        for k in list(b.open):
            b.cancel(k)
        for o in plan(b, target, self.allocation):
            b.submit(o)
        self.next_due = len(self.history) + spec.rebalance
        self.entered = True

    def apply(self, msg: Record) -> Record:
        """Process one instruction, returning the complete account and new events."""
        b = self.b
        begin = len(b.events)
        before = b.balance()
        op = msg["op"]
        error = ""
        self.target = {}
        if op == "frame":
            original = b.session
            try:
                self._frame(msg)
            except (ValueError, KeyError, TypeError) as exc:
                if b.session is not original:
                    raise
                b.connected = False
                b.paused = True
                for key in list(b.open):
                    b.cancel(key)
                error = type(exc).__name__
        elif op == "submit":
            b.submit(Order(**msg["order"]))
        elif op == "cancel":
            b.cancel(msg["key"])
        elif op == "replace":
            b.replace(msg["key"], Order(**msg["order"]))
        elif op in ("pause", "stop", "disconnect"):
            b.paused = True
            if op == "disconnect":
                b.connected = False
            for key in list(b.open):
                b.cancel(key)
        elif op == "resume":
            if b.killed or not b.connected or not b.reconciled:
                raise ValueError("recovery required")
            b.paused = False
        elif op == "kill":
            b.kill()
        elif op == "reconcile":
            b.reconciled = (
                math.isclose(b.cash, msg["cash"], abs_tol=1e-8, rel_tol=0)
                and msg["positions"] == {s: v.shares for s, v in b.book.items()}
                and sorted(b.open) == sorted(msg["open"])
            )
            if not b.reconciled:
                b.paused = True
        elif op != "start":
            raise ValueError("unknown command")
        a = b.balance()
        if not math.isclose(
            a.equity,
            b.initial + a.realised + a.unrealised + a.dividends - a.fees - a.borrow,
            rel_tol=1e-10,
            abs_tol=1e-7,
        ):
            raise ArithmeticError("unbalanced journal")
        return dict(
            balance=asdict(a),
            at=b.now if b.session else None,
            positions={s: asdict(v) for s, v in b.book.items()},
            marks=b.marks,
            working=[asdict(o) for o in b.open.values()],
            events=[asdict(e) for e in b.events[begin:]],
            target=self.target,
            connected=b.connected,
            paused=b.paused,
            killed=b.killed,
            reconciled=b.reconciled,
            alert=b.alert,
            error=error,
            drawdown=a.equity / b.peak - 1,
            turnover=(a.traded - before.traded) / before.equity
            if before.equity > 0
            else None,
            change=a.equity - before.equity,
        )


class Journal:
    """Serialize writers with BEGIN IMMEDIATE and verify all prior receipts before use."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def run(self, commands: list[tuple[str, Record]]) -> list[Record]:
        """Commit an atomic batch. Exact retries are no-ops, conflicting IDs fail."""
        if not self.path.exists() and (not commands or commands[0][1]["op"] != "start"):
            raise FileNotFoundError(self.path)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS ledger(id TEXT PRIMARY KEY, command TEXT NOT NULL, receipt TEXT NOT NULL)"
            )
            rows = db.execute(
                "SELECT id,command,receipt FROM ledger ORDER BY rowid"
            ).fetchall()
            seen: dict[str, str] = {}
            reports = []
            account = None
            chain = ""
            for key, raw, expected in [
                *rows,
                *[(k, encode(m), None) for k, m in commands],
            ]:
                if key in seen:
                    if raw != seen[key]:
                        raise ValueError("idempotency conflict")
                    continue
                if not key:
                    raise ValueError("event ID required")
                seen[key] = raw
                msg = json.loads(raw)
                if account is None:
                    if msg["op"] != "start":
                        raise ValueError("initialisation required")
                    account = Account(msg)
                elif msg["op"] == "start":
                    raise ValueError("account already exists")
                receipt = account.apply(msg)
                chain = hashlib.sha256(
                    encode(
                        dict(parent=chain, id=key, command=msg, receipt=receipt)
                    ).encode()
                ).hexdigest()
                encoded = encode(dict(id=key, op=msg["op"], digest=chain, **receipt))
                if expected is None:
                    db.execute("INSERT INTO ledger VALUES(?,?,?)", (key, raw, encoded))
                elif expected != encoded:
                    raise ValueError("replay mismatch")
                reports.append(json.loads(encoded))
            return reports

    def export(self, output: Path) -> None:
        """Write replay-verified performance, orders and provenance outside Git."""
        reports = self.run([])
        output.mkdir(parents=True, exist_ok=False)
        (output / "reports.json").write_text(json.dumps(reports, indent=2))
        pd.DataFrame(
            [
                dict(
                    id=r["id"],
                    at=r["at"],
                    turnover=r["turnover"],
                    change=r["change"],
                    **r["balance"],
                )
                for r in reports
                if r["op"] == "frame"
            ]
        ).to_csv(output / "daily.csv", index=False)
        pd.DataFrame([e for r in reports for e in r["events"]]).to_csv(
            output / "transactions.csv", index=False
        )
        (output / "manifest.json").write_text(
            encode(
                dict(
                    mode="local_simulation",
                    package=package_source_hash(),
                    commands=len(reports),
                    digest=reports[-1]["digest"],
                    files={
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in output.iterdir()
                    },
                )
            )
        )
