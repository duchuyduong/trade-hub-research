# External paper account contract

[Alpaca Paper](https://docs.alpaca.markets/us/docs/paper-trading) has a separate HTTP authority and credentials. Its [order API](https://docs.alpaca.markets/us/reference/postorder) and [client ID lookup](https://docs.alpaca.markets/us/reference/getorderbyclientorderid) permit reconciliation without an SDK. [Interactive Brokers](https://www.interactivebrokers.com/support/faq/content/get-api-access-629299016) also offers paper access, with distinct account, session and gateway requirements. This version implements only Alpaca. No brokerage software or credentials are distributed. Verify service terms, jurisdiction and IEX feed entitlements with the provider.

## Operator setup

Use a dedicated empty USD paper account, no concurrent orders or other clients, and one approved US equity. Confirm the account UUID, asset UUID, symbol and starting cash independently in the paper environment. Obtain specific permission before authenticated tests. Supply TH_MODE=alpaca-paper, TH_PAPER_ACCOUNT, TH_PAPER_KEY and TH_PAPER_SECRET through a private local environment. Never use live credentials. Keep one durable SQLite file per account outside Git. Do not reset it after uncertainty.

```python
from trade_hub.trading.alpaca import AlpacaPaper
from trade_hub.trading.contracts import Contract
from trade_hub.trading.risk import Limits

# Operator-supplied path, verified IDs, symbol and cash.
gateway = AlpacaPaper.from_environment(
    path, Contract(asset_id, symbol), starting_cash,
    Limits(order=100, outstanding=100, position=0.1, stale_seconds=10),
)
# Only after explicit paper authorisation, gateway.reconcile() reads account state.
```

The [gateway](../trade_hub/trading/alpaca.py) accepts whole-share, long-only day limits at or above one dollar, in cents. Use a unique client key of up to 48 alphanumeric, underscore or hyphen characters. It does not automatically route simulated orders. A single operator submits one intent at a time. TLS requests use fixed paper and quote hosts, no redirects or automatic retry, an eight-second socket timeout, a one-megabyte response bound and at least half a second between starts per transport.

Before POST the gateway checks account and contract, settled journal cash versus reported cash within one cent, exact position, absence of open orders, buying power, session, quote freshness, exposure and sampled loss limits. It commits an unknown intent first. Never retry a POST after timeout. Reopen the same database and poll the same client ID. Repeated cumulative quantities add no executions. Poll reports observation time and incremental average economics, without asserting exchange fill timestamps. Unknown or inconsistent state blocks further submissions. Investigate unresolved IDs with the broker. No automatic override exists.

Cancel polls again after DELETE. A pending cancellation is still outstanding. Kill persists a permanent lock before attempting cancellation. Confirm status separately if disconnected. Reconcile after terminal updates and before further activity. Fees, distributions, transfers and manual trades can cause a mismatch requiring manual review. Broker reads are sequential, risk is sampled at preflight, and prices can move before execution. No continuous surveillance, account-wide margin model or authenticated acceptance is claimed. Offline tests inject timeouts, stale quotes, wrong identities and repeated partial fills. Live routing is absent.
