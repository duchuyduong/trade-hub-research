# Local paper journal

Use a fresh directory outside the checkout. This is a deterministic session processor. It accepts explicit events and never polls a brokerage account.

```sh
work=$(mktemp -d)
trade-hub-paper demo "$work/demo.db" --output "$work/reports"
trade-hub-paper inspect "$work/demo.db"
trade-hub-paper stop "$work/demo.db" --id halt-1
trade-hub-paper resume "$work/demo.db" --id resume-1
trade-hub-paper replay "$work/demo.db" --output "$work/replay"
trade-hub-paper start "$work/manual.db" --cash 10000
```

For manual input, save the following artificial JSON array outside Git as messages.json and run `trade-hub-paper apply "$work/manual.db" --input messages.json`.

```json
[
  {"id":"d1","command":{"op":"frame","close":"2024-01-02T21:00:00Z","quotes":{"X":{"price":100,"volume":100,"observed":"2024-01-02T21:00:00Z"}}}},
  {"id":"o1","command":{"op":"submit","order":{"key":"buy1","asset":"X","quantity":2}}},
  {"id":"d2","command":{"op":"frame","close":"2024-01-03T21:00:00Z","quotes":{"X":{"price":101,"volume":100,"observed":"2024-01-03T21:00:00Z"}}}}
]
```

An initial command with op start, cash, optional strategy (Strategy fields), allocation, limits and execution can instead initialise a fresh database through apply. See [demo](../trade_hub/trading/__main__.py). Quotes optionally carry borrow and an action object with split, dividend or settlement. Supply one complete frame per calendar session. Explicit disconnect, pause and stop cancel working orders. Resume requires connectivity and reconciliation. Kill permanently disables the local account. A reconcile message requires cash, positions (signed shares including zero balances) and open (working keys). A mismatch pauses the account. Cancel requires key, replace requires key and a new order.

A single SQLite transaction serialises each batch. Replaying a command ID with identical content is safe. A conflicting ID or changed historical receipt aborts the transaction. A rejected frame records an error, pauses the account and requires a valid frame before resume. Inspect reports.json for each decision, order and risk state. Daily CSV records equity changes and turnover, transactions CSV records acknowledgements and executions. A chained SHA-256 digest binds commands and receipts. Keep the manifest separately to detect truncation. Local hashes cannot protect against a malicious operator rewriting all evidence.

Replay verifies the entire journal on each invocation. Prefer batches for long histories. Back up the database before software changes. Replay mismatches require investigation on the originating version. The simulation has no real-time scheduler, exchange calendar discovery, broker connectivity or encrypted storage.
