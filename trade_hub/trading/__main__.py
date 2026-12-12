"""Operate only a local paper journal. No external account or transport."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from .paper import Journal, Record, encode


def demo() -> list[tuple[str, Record]]:
    """Artificial raw close stream. The small first fill illustrates partial execution."""
    commands: list[tuple[str, Record]] = [
        (
            "init",
            dict(
                op="start",
                cash=10000,
                synthetic=True,
                strategy=dict(
                    kind="momentum_long", lookback=2, skip=0, holdings=1, rebalance=3
                ),
                allocation=0.5,
            ),
        )
    ]
    for i, p in enumerate([100, 102, 104, 103, 106, 108, 107, 109]):
        t = datetime(2024, 1, [2, 3, 4, 5, 8, 9, 10, 11][i], 21, tzinfo=UTC)
        quotes = {
            s: dict(price=v, volume=100 if i == 3 else 10000, observed=t)
            for s, v in [("X", p), ("Y", 200 - p)]
        }
        commands.append((f"session-{i}", dict(op="frame", close=t, quotes=quotes)))
    return commands


def main() -> None:
    """Apply explicit commands, verify history or export a fresh report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "start",
            "demo",
            "apply",
            "inspect",
            "pause",
            "resume",
            "stop",
            "kill",
            "disconnect",
            "replay",
        ],
    )
    parser.add_argument("db", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--cash", type=float, default=100000)
    args = parser.parse_args()
    j = Journal(args.db)
    commands: list[tuple[str, Record]] = []
    if args.action == "demo":
        if args.db.exists():
            parser.error("demo requires a fresh account")
        commands = demo()
    elif args.action == "apply":
        if not args.input:
            parser.error("--input required")
        commands = [(r["id"], r["command"]) for r in json.loads(args.input.read_text())]
    elif args.action == "start":
        commands = [("init", dict(op="start", cash=args.cash))]
    elif args.action not in ("inspect", "replay"):
        if not args.id:
            parser.error("unique --id required")
        commands = [(args.id, dict(op=args.action))]
    reports = j.run(commands)
    if args.output:
        j.export(args.output)
    print(encode(reports[-1]))


if __name__ == "__main__":
    main()
