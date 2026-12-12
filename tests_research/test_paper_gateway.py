"""All account identifiers and HTTP responses here are artificial."""

from datetime import UTC, datetime

import pytest

from trade_hub.trading.alpaca import AlpacaPaper, PaperHTTP, money
from trade_hub.trading.contracts import Contract, Order
from trade_hub.trading.risk import Limits

NOW = datetime(2024, 1, 2, 15, tzinfo=UTC)
BUY = Order("one", "id", 4, "limit", 10)
NEXT = Order("two", "id", 1, "limit", 10)


class Mock:
    def __init__(self):
        self.account = dict(
            id="test",
            status="ACTIVE",
            currency="USD",
            trading_blocked=False,
            account_blocked=False,
            cash="100",
            buying_power="100",
            equity="100",
            last_equity="100",
        )
        self.asset = {
            "id": "id",
            "symbol": "X",
            "class": "us_equity",
            "tradable": True,
            "status": "active",
        }
        self.positions = []
        self.quote = dict(t=NOW.isoformat(), bp=9, ap=10)
        self.market = dict(timestamp=NOW.isoformat(), is_open=True)
        self.posts = 0
        self.timeout = False
        self.working = []

    def __call__(self, method, path, body=None):
        if method == "POST":
            self.posts += 1
            self.row = dict(
                **body,
                asset_id="id",
                status="accepted",
                filled_qty="0",
                filled_avg_price=None,
                id="remote",
            )
            if self.timeout:
                raise TimeoutError
            return self.row
        if method == "DELETE":
            assert path == "/orders/remote"
            self.row.update(status="canceled")
            return None
        if path.startswith("/orders:"):
            return self.row
        return {
            "/positions": self.positions,
            "/assets/X": self.asset,
            "/account": self.account,
            "/clock": self.market,
            "/stocks/X/quotes/latest?feed=iex": dict(symbol="X", quote=self.quote),
            "/orders?status=open": self.working,
        }[path]


def connect(path, mock):
    return AlpacaPaper(
        path / "test.db", "test", Contract("id", "X"), 100, Limits(), mock, lambda: NOW
    )


def test_lost_ack_restart_partial_duplicate_cancel_and_kill(tmp_path):
    m = Mock()
    m.timeout = True
    with pytest.raises(TimeoutError):
        connect(tmp_path, m).submit(BUY)
    broker = connect(tmp_path, m)
    for o in (BUY, NEXT):
        with pytest.raises(ValueError):
            broker.submit(o)
    assert m.posts == 1
    m.row.update(filled_qty="2", filled_avg_price="9", status="partially_filled")
    assert broker.poll("one").shares == 2
    assert broker.poll("one").shares == 0
    m.row.update(filled_qty="1")
    with pytest.raises(ValueError):
        broker.poll("one")
    m.row.update(filled_qty="2")
    assert broker.cancel("one").state == "canceled"
    with pytest.raises(ValueError):
        broker.submit(NEXT)
    m.positions = [dict(asset_id="id", qty=2)]
    m.account.update(cash="82")
    assert broker.reconcile() == (2, 82)
    m.timeout = False
    assert broker.submit(Order("sale", "id", -2, "limit", 10)).state == "accepted"
    broker.kill()
    assert m.row["status"] == "canceled"
    with pytest.raises(ValueError):
        connect(tmp_path, m).submit(NEXT)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("account", "id", "other"),
        ("account", "currency", "EUR"),
        ("account", "cash", 10),
        ("account", "buying_power", 1),
        ("account", "equity", 75),
        ("asset", "tradable", False),
        ("quote", "t", "2024-01-01T00:00:00Z"),
        ("market", "is_open", False),
        ("quote", "bp", 11),
    ],
)
def test_preflight_denials(tmp_path, section, field, value):
    m = Mock()
    getattr(m, section)[field] = value
    with pytest.raises(ValueError):
        connect(tmp_path, m).submit(BUY)
    assert not m.posts


def test_full_fill_delta_and_unrecognised_states(tmp_path):
    m = Mock()
    broker = connect(tmp_path, m)
    broker.submit(BUY)
    m.row.update(status="unknown")
    with pytest.raises(ValueError):
        broker.poll("one")
    m.row.update(status="partially_filled", filled_qty=2, filled_avg_price=9)
    broker.poll("one")
    m.row.update(status="filled", filled_qty=4, filled_avg_price=9.5)
    fill = broker.cancel("one")
    assert (fill.shares, fill.price) == (2, 10)
    assert broker.poll("one").shares == 0
    with pytest.raises(ValueError):
        broker.submit(Order("bad", "id", 1))
    with pytest.raises(ValueError):
        AlpacaPaper(
            tmp_path / "test.db", "other", Contract("id", "X"), 100, Limits(), m
        )
    with pytest.raises(ValueError):
        money("NaN")


def test_fixed_transport(monkeypatch, tmp_path):
    import http.client

    monkeypatch.delenv("TH_MODE", raising=False)
    with pytest.raises(ValueError):
        AlpacaPaper.from_environment(
            tmp_path / "test.db", Contract("id", "X"), 100, Limits()
        )
    hosts = []

    class Response:
        status = 200

        def __init__(self, host, timeout):
            hosts.append(host)

        def request(self, *args):
            pass

        def getresponse(self):
            return self

        def read(self, size):
            return b"{}"

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Response)
    monkeypatch.setenv("TH_PAPER_KEY", "test-only")
    monkeypatch.setenv("TH_PAPER_SECRET", "test-only")
    api = PaperHTTP()
    assert api("GET", "/account") == {}
    Response.status = 302
    with pytest.raises(ConnectionError):
        api("GET", "/stocks/X")
    assert hosts == ["paper-api.alpaca.markets", "data.alpaca.markets"]
