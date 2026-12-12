# Architecture and decisions

```mermaid
flowchart TD
  Provider[Historical sources] --> Store[Observed SQLite vintages]
  Store --> Audit[Calendar and action checks]
  Audit --> Research[Validated wealth series]
  Research --> Signal[Strategy and allocation]
  Signal --> Fixed[Fixed wealth-unit account]
  Signal --> Lifecycle[Lifecycle and capacity account]
  Signal --> Export[JSON targets]
  Export --> Comparison[Separate comparison process]
  Frames[Raw session frames] --> Journal[Local command journal]
  Journal --> Engine[Share simulator]
  Engine --> History[Forward signal levels]
  History --> Signal
  Signal --> Plan[Signed order plan]
  Plan --> Risk[Reservations and risk]
  Risk --> Engine
  Engine --> Receipt[Account and event receipts]
  Operator[Explicit paper operator] --> Gate[Account and quote preflight]
  Gate --> Intent[Durable intent]
  Intent --> Paper[Alpaca paper only]
  Paper --> Reconcile[Cumulative fill reconciliation]
  Reconcile --> Gate
```

## Decision 1 — Separate economic units

The research engines in research/engine.py and research/market.py remain the reference contracts. The [session broker](execution.md) maintains raw shares. Signal levels incorporate reinvestment, while actual simulated dividends enter cash. Position counts can diverge even under identical signals. Historical snapshots cannot satisfy the external quote requirement.

## Decision 2 — Commands before effects

[Local simulation](paper.md) persists commands and receipts together, then verifies deterministic reconstruction. Replay costs grow with journal length. External orders have a different failure boundary. The [paper gateway](broker.md) commits an intent before transport and blocks retries after uncertainty. Polling reads broker state without creating orders. No automatic connection exists between the two ledgers.

## Decision 3 — Small interfaces

Trading contracts depend only on the standard library. Risk consumes contracts. The simulator consumes both. The strategy bridge calls research functions and converts target weights to orders. The journal composes these modules. The optional HTTP gateway consumes order contracts and limits directly. Offline comparisons exchange dated files with a separate interpreter. No exchange SDK, background service or dashboard is required.
