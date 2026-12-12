"""Opt-in paper REST gateway for one dedicated USD cash account and asset."""

from __future__ import annotations

import http.client
import json
import os
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

from .contracts import Contract, Event, Order
from .risk import Limits


class Transport(Protocol):
    def __call__(
        self, method: str, path: str, body: dict[str, str] | None = None
    ) -> Any: ...


class PaperHTTP:
    """Fixed TLS destinations, no redirects, proxies, retries or URL credentials."""

    def __init__(self) -> None:
        self.last = 0.0
        self.headers = {
            "APCA-API-KEY-ID": os.environ["TH_PAPER_KEY"],
            "APCA-API-SECRET-KEY": os.environ["TH_PAPER_SECRET"],
            "Content-Type": "application/json",
        }

    def __call__(
        self, method: str, path: str, body: dict[str, str] | None = None
    ) -> Any:
        time.sleep(max(0, self.last + 0.5 - time.monotonic()))
        self.last = time.monotonic()
        host = (
            "data.alpaca.markets"
            if path.startswith("/stocks/")
            else "paper-api.alpaca.markets"
        )
        try:
            with closing(http.client.HTTPSConnection(host, timeout=8)) as conn:
                conn.request(
                    method,
                    "/v2" + path,
                    json.dumps(body) if body else None,
                    self.headers,
                )
                response = conn.getresponse()
                data = response.read(1_000_001)
                if 200 <= response.status < 300 and len(data) <= 1_000_000:
                    return json.loads(data) if data else None
        except (OSError, http.client.HTTPException, ValueError):
            pass
        raise ConnectionError("paper request uncertain, reconcile by client ID")


def utc() -> datetime:
    return datetime.now(UTC)


def money(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("nonfinite broker value")
    return result


class AlpacaPaper:
    """One serialized operator per journal. Unknown submissions are never retried."""

    def __init__(
        self,
        path: Path,
        account: str,
        contract: Contract,
        initial_cash: float,
        limits: Limits,
        transport: Transport,
        clock: Callable[[], datetime] = utc,
    ) -> None:
        if (
            not account.strip()
            or not re.fullmatch("[A-Z]{1,5}", contract.symbol)
            or money(initial_cash) <= 0
        ):
            raise ValueError("invalid dedicated account")
        self.path, self.account, self.contract, self.limits, self.api, self.clock = (
            path,
            account,
            contract,
            limits,
            transport,
            clock,
        )
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS control(account TEXT PRIMARY KEY,asset TEXT,symbol TEXT,base TEXT,peak TEXT,locked INTEGER);
            CREATE TABLE IF NOT EXISTS orders(key TEXT PRIMARY KEY,qty INTEGER,price TEXT,status TEXT,filled INTEGER,average TEXT,remote TEXT);
            CREATE TABLE IF NOT EXISTS audit(at TEXT,key TEXT,state TEXT,filled INTEGER,average TEXT);
            """)
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT account,asset,symbol,base FROM control").fetchone()
            identity = (
                account,
                contract.security_id,
                contract.symbol,
                str(money(initial_cash).normalize()),
            )
            if row is None:
                db.execute(
                    "INSERT INTO control VALUES(?,?,?,?,?,0)", (*identity, identity[-1])
                )
            elif row != identity:
                raise ValueError("journal identity mismatch")

    @classmethod
    def from_environment(
        cls, path: Path, contract: Contract, initial_cash: float, limits: Limits
    ) -> AlpacaPaper:
        """Requires explicit paper opt-in and dedicated environment credentials."""
        if os.environ.get("TH_MODE") != "alpaca-paper":
            raise ValueError("paper mode disabled")
        return cls(
            path,
            os.environ["TH_PAPER_ACCOUNT"],
            contract,
            initial_cash,
            limits,
            PaperHTTP(),
        )

    def _account(self) -> dict[str, Any]:
        a = self.api("GET", "/account")
        if (
            a["id"] != self.account
            or a["status"] != "ACTIVE"
            or a["currency"] != "USD"
            or a["trading_blocked"] is not False
            or a["account_blocked"] is not False
        ):
            raise ValueError("paper account unavailable")
        return dict(a)

    def _fresh(self, stamp: str) -> None:
        now = self.clock()
        if (
            not 0
            <= (now - datetime.fromisoformat(stamp)).total_seconds()
            <= self.limits.stale_seconds
        ):
            raise ValueError("stale or future observation")

    def _balances(
        self, db: sqlite3.Connection, account: dict[str, Any], base: str
    ) -> tuple[int, Decimal]:
        c = self.contract
        cash = money(base)
        shares = 0
        for qty, n, avg in db.execute("SELECT qty,filled,average FROM orders"):
            signed = n if qty > 0 else -n
            cash -= signed * money(avg)
            shares += signed
        held = self.api("GET", "/positions")
        if (
            self.api("GET", "/orders?status=open") != []
            or abs(money(account["cash"]) - cash) > Decimal(".01")
            or (
                held != []
                if shares == 0
                else len(held) != 1
                or held[0]["asset_id"] != c.security_id
                or money(held[0]["qty"]) != shares
            )
        ):
            raise ValueError("cash, orders or positions disagree")
        return shares, cash

    def reconcile(self) -> tuple[int, Decimal]:
        """Compare confirmed cumulative fills with a quiescent dedicated account."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM orders WHERE status NOT IN ('filled','expired','canceled','rejected')"
            ).fetchone():
                raise ValueError("poll unresolved orders first")
            base, peak = db.execute("SELECT base,peak FROM control").fetchone()
            account = self._account()
            result = self._balances(db, account, base)
            db.execute(
                "UPDATE control SET peak=?",
                (str(max(money(account["equity"]), money(peak))),),
            )
            return result

    def _reserve(self, o: Order) -> dict[str, str]:
        c = self.contract
        if (
            not re.fullmatch("[a-zA-Z0-9_-]{1,48}", o.key)
            or o.asset != c.security_id
            or o.kind != "limit"
            or o.trigger is None
            or o.quantity != int(o.quantity)
            or o.trigger < 1
            or round(o.trigger, 2) != o.trigger
        ):
            raise ValueError("require whole-share USD limit order")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            base, peak, locked = db.execute(
                "SELECT base,peak,locked FROM control"
            ).fetchone()
            if (
                locked
                or db.execute(
                    "SELECT 1 FROM orders WHERE key=? OR status NOT IN ('canceled','expired','rejected','filled')",
                    (o.key,),
                ).fetchone()
            ):
                raise ValueError("locked, duplicate or unresolved order")
            account = self._account()
            asset = self.api("GET", "/assets/" + c.symbol)
            if (
                asset["id"] != c.security_id
                or asset["symbol"] != c.symbol
                or asset["class"] != "us_equity"
                or asset["status"] != "active"
                or asset["tradable"] is not True
            ):
                raise ValueError("unresolved contract")
            shares, cash = self._balances(db, account, base)
            quote = self.api("GET", f"/stocks/{c.symbol}/quotes/latest?feed=iex")
            x = quote["quote"]
            market = self.api("GET", "/clock")
            self._fresh(x["t"])
            self._fresh(market["timestamp"])
            if (
                market["is_open"] is not True
                or quote["symbol"] != c.symbol
                or not 0 < money(x["bp"]) <= money(x["ap"])
            ):
                raise ValueError("closed session or invalid quote")
            limits = self.limits
            equity = money(account["equity"])
            prior = money(account["last_equity"])
            high = max(money(peak), equity)
            px = max(money(x["ap"]), money(o.trigger))
            value = abs(int(o.quantity)) * px
            worst = max(shares, shares + int(o.quantity)) * px
            if (
                prior <= 0
                or equity <= 0
                or shares + o.quantity < 0
                or value > money(min(limits.order, limits.outstanding))
                or worst
                > equity * money(min(limits.position, limits.gross, limits.net))
                or (
                    o.quantity > 0
                    and value
                    > min(cash, money(account["cash"]), money(account["buying_power"]))
                )
                or equity <= prior * (1 - money(limits.loss))
                or equity <= high * (1 - money(limits.drawdown))
            ):
                raise ValueError("paper risk limit")
            db.execute("UPDATE control SET peak=?", (str(high),))
            db.execute(
                "INSERT INTO orders VALUES(?,?,?,'unknown',0,'0','')",
                (o.key, int(o.quantity), str(o.trigger)),
            )
            db.execute(
                "INSERT INTO audit VALUES(?,?,'unknown',0,'0')",
                (self.clock().isoformat(), o.key),
            )
        return dict(
            symbol=c.symbol,
            qty=str(abs(int(o.quantity))),
            side="buy" if o.quantity > 0 else "sell",
            type="limit",
            limit_price=str(o.trigger),
            time_in_force="day",
            client_order_id=o.key,
        )

    def _record(self, key: str, r: dict[str, Any]) -> Event:
        """Persist cumulative fills. A repeated acknowledgement never adds shares."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT qty,price,status,filled,average,remote FROM orders WHERE key=?",
                (key,),
            ).fetchone()
            if not row:
                raise ValueError("unknown local identity")
            qty, price, old, n, avg, remote = row
            status = r["status"]
            total = money(r["filled_qty"])
            mean = money(r["filled_avg_price"]) if total else Decimal(0)
            if (
                r["client_order_id"] != key
                or r["asset_id"] != self.contract.security_id
                or r["symbol"] != self.contract.symbol
                or r["type"] != "limit"
                or r["time_in_force"] != "day"
                or money(r["limit_price"]) != money(price)
                or money(r["qty"]) != abs(qty)
                or r["side"] != ("buy" if qty > 0 else "sell")
                or not re.fullmatch("[a-zA-Z0-9-]+", r["id"])
                or remote
                and r["id"] != remote
                or not n <= total <= abs(qty)
                or int(total) != total
                or total
                and mean <= 0
                or total == n
                and mean != money(avg)
                or status
                not in (
                    "new",
                    "accepted",
                    "partially_filled",
                    "pending_new",
                    "pending_cancel",
                    "filled",
                    "rejected",
                    "expired",
                    "canceled",
                )
                or (status == "filled") != (total == abs(qty))
                or old in ("filled", "expired", "canceled", "rejected")
                and (old != status or n != total)
            ):
                raise ValueError("ambiguous broker update")
            now = self.clock()
            db.execute(
                "UPDATE orders SET status=?,filled=?,average=?,remote=? WHERE key=?",
                (status, int(total), str(mean), r["id"], key),
            )
            if status != old or n != total:
                db.execute(
                    "INSERT INTO audit VALUES(?,?,?,?,?)",
                    (now.isoformat(), key, status, int(total), str(mean)),
                )
            delta = int(total) - n
            return Event(
                now,
                key,
                status,
                "broker observation",
                delta if qty > 0 else -delta,
                float((total * mean - n * money(avg)) / delta) if delta else 0,
            )

    def submit(self, order: Order) -> Event:
        """Commit intent before the single POST. Timeout leaves an unresolved key."""
        body = self._reserve(order)
        return self._record(order.key, self.api("POST", "/orders", body))

    def poll(self, key: str) -> Event:
        self._account()
        if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", key):
            raise ValueError("invalid identity")
        return self._record(
            key, self.api("GET", "/orders:by_client_order_id?client_order_id=" + key)
        )

    def cancel(self, key: str) -> Event:
        current = self.poll(key)
        if current.state in ("filled", "expired", "rejected", "canceled"):
            return current
        with closing(sqlite3.connect(self.path)) as db:
            remote = db.execute(
                "SELECT remote FROM orders WHERE key=?", (key,)
            ).fetchone()[0]
        self.api("DELETE", "/orders/" + remote)
        return self.poll(key)

    def kill(self) -> None:
        """Latch before attempting cancellation, including across disconnects."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE control SET locked=1")
            keys = db.execute(
                "SELECT key FROM orders WHERE status NOT IN ('filled','canceled','expired','rejected')"
            ).fetchall()
        for (key,) in keys:
            self.cancel(key)
