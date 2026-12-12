"""Standalone JSON consumer for a separately installed Backtrader environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import backtrader as bt


class Bars(bt.feed.DataBase):
    """Feed one supplied session per row."""

    def start(self) -> None:
        super().start()
        self.rows = iter(self.p.dataname)

    def _load(self) -> bool:
        row = next(self.rows, None)
        if row is None:
            return False
        date, values = row
        self.lines.datetime[0] = bt.date2num(datetime.fromisoformat(date))
        for line, value in zip(
            (self.open, self.high, self.low, self.close, self.volume),
            values,
            strict=True,
        ):
            line[0] = value
        self.openinterest[0] = 0
        return True


class Targets(bt.Strategy):
    """Rebalance at target dates and record cumulative broker notifications."""

    params = (("targets", None), ("limit_offset", None))

    def __init__(self) -> None:
        self.days: list[dict[str, Any]] = []
        self.orders: list[dict[str, Any]] = []
        self.trades: list[dict[str, Any]] = []

    def next(self) -> None:
        date = str(self.datetime.date())
        self.days.append(
            dict(
                date=date,
                equity=self.broker.getvalue(),
                cash=self.broker.getcash(),
                positions={d._name: self.getposition(d).size for d in self.datas},
            )
        )
        if date not in self.p.targets:
            return
        for order in self.broker.get_orders_open():
            self.cancel(order)
        for d in self.datas:
            w = self.p.targets[date][d._name]
            options: dict[str, Any] = {}
            if self.p.limit_offset is not None:
                buy = w * self.broker.getvalue() > self.getposition(d).size * d.close[0]
                options = dict(
                    exectype=bt.Order.Limit,
                    price=d.close[0] * (1 + (-1 if buy else 1) * self.p.limit_offset),
                )
            self.order_target_percent(data=d, target=w, **options)

    def notify_order(self, order: Any) -> None:
        e = order.executed
        self.orders.append(
            dict(
                ref=order.ref,
                asset=order.data._name,
                status=order.getstatusname(),
                at=bt.num2date(e.dt).isoformat() if e.dt else None,
                shares=e.size,
                average=e.price,
                commission=e.comm,
            )
        )

    def notify_trade(self, trade: Any) -> None:
        self.trades.append(
            dict(
                asset=trade.data._name,
                size=trade.size,
                closed=trade.isclosed,
                pnl=trade.pnlcomm,
            )
        )


def run(
    source: Path,
    output: Path,
    cash: float = 100,
    fee: float = 0,
    slippage: float = 0,
    clip: int | None = None,
    limit: float | None = None,
) -> None:
    """Decimal commission/slippage, optional share cap and relative limit offset."""
    if (
        not math.isfinite(cash)
        or cash <= 0
        or not 0 <= fee < 1
        or not 0 <= slippage < 1
        or (clip is not None and clip < 1)
        or (limit is not None and not 0 <= limit < 1)
    ):
        raise ValueError("invalid assumptions")
    raw = source.read_bytes()
    plan = json.loads(raw)
    engine = bt.Cerebro(stdstats=False)
    for name, bars in plan["bars"].items():
        engine.adddata(
            Bars(dataname=list(zip(plan["dates"], bars, strict=True))), name=name
        )
    engine.broker.setcash(cash)
    engine.broker.setcommission(commission=fee)
    engine.broker.set_slippage_perc(slippage)
    engine.broker.set_filler(bt.fillers.FixedSize(size=clip))
    engine.addstrategy(Targets, targets=plan["targets"], limit_offset=limit)
    result = engine.run()[0]
    with output.open("x") as out:
        json.dump(
            dict(
                days=result.days,
                orders=result.orders,
                trades=result.trades,
                sha256=hashlib.sha256(raw).hexdigest(),
                version=bt.__version__,
                cash=cash,
                fee=fee,
                slippage=slippage,
                clip=clip,
                limit=limit,
            ),
            out,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cash", type=float, default=100)
    parser.add_argument("--fee", type=float, default=0)
    parser.add_argument("--slippage", type=float, default=0)
    parser.add_argument("--clip", type=int)
    parser.add_argument("--limit", type=float)
    run(**vars(parser.parse_args()))
