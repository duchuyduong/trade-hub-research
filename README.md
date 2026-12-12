# Trade Hub Research

A private release candidate for reproducible quantitative finance research: causal signals, explicit portfolio accounting, independent numerical references and auditable data contracts. The validated software platform is distinct from the **blocked broad historical equity study**. No executable-alpha, survivorship-free universe or point-in-time accounting-factor replication is claimed.

## Reproduce the software checks

Python 3.11–3.13 are supported. Raw market data and credentials are unnecessary for tests or the default CI.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-research.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q --cov=trade_hub
python -m trade_hub.research --synthetic --walk-forward --output results/fixed
python -m trade_hub.research.lifecycle --synthetic --output results/lifecycle
```

Synthetic experiments demonstrate mechanics only. Each new output directory records source/input hashes, configuration and a completed or failed status. Do not overwrite earlier runs. See [verification](docs/release/verification.md) for actual tested versions, counts, checks and limitations.

## Architecture

| Layer | Implementation | Evidence boundary |
|---|---|---|
| Acquisition | Paced asynchronous transport and immutable observed SQLite vintages; guarded read-only MariaDB recovery and exact-decimal Parquet | Observation time is not historical public availability; no source data are bundled. |
| Contracts | Explicit session calendar, stable-ID/state/borrow/event inputs and dated filing vintages | Missing identities, prices, terminal distributions or publication times cannot be inferred. |
| Simulation | Separate complete-panel wealth-unit and lifecycle/capacity accounts | Hypothetical fractional execution, costs and financing; no broker or exchange replication. |
| Inference | Chronological evaluation, development-only selection, bootstrap/Holm and FF3/HAC | Used holdouts are exploratory; no winner or parameter is selected from them. |
| Acceptance | Exact panel, liquidity, per-session comparison, parent receipts, role and protocol binding | Local integrity controls; hashes do not authenticate market truth, ownership or licensing. |
| Release | Explicit per-file allowlist and entire fresh-history scans | Original history, vendor copies, raw data and daily outputs are excluded. |

The maintained library includes momentum/FIP variants, reversal, trend, low volatility, fixed covariance shrinkage, minimum variance, risk parity and estimated beta neutrality. These are transparent research implementations, with mathematical assumptions and independent references in [the specification](docs/mathematics.md).

## Research status

The original frozen 20-track primary cohort remains intact, and all **126 planned primary accounts remain blocked before performance** on unresolved corporate-action/identity conflicts. No blocked security has been removed or replaced. The [blocked registry](release/blocked-primary.json) retains all selected tracks and specifications.

A separate preregistered six-stock, survivor-conditioned vendor sensitivity had negative incremental FIP findings. It does not validate the broad equity study or establish investable alpha. Original numerical reports and all positive/negative outcomes remain unchanged in the original private repository; they are withheld here pending redistribution review. No research result was changed to improve performance, and no new holdout was opened or optimised.

Read the unchanged [primary protocol](docs/historical-equity-protocol.md), [amendment](docs/historical-equity-amendment.md), [independent PR #6 review](docs/release/pr6-review.md), [research status](docs/release/research-status.md) and [release gates](docs/release-checklist.md). The French industry study remains a separate experiment; its data are not downloaded by default CI.

## Data and licensing

This repository contains no MariaDB files, Parquet/Arrow snapshots, provider payloads, per-security histories, generated daily portfolios, vendor source copies or original Git objects. Read-only recovery requires explicit local inputs under [the migration contract](docs/data-migration.md). Empirical data must remain in private storage and satisfy the acceptance contract before use.

No repository-wide licence has been chosen or granted. The owner retains that decision. Dependency licences remain separate; [the licensing review](docs/licensing.md) and [third-party inventory](THIRD_PARTY_NOTICES.md) describe evidence and unresolved distribution obligations. This is a **private review candidate**, not an approved public release.

[Contribution guide](CONTRIBUTING.md) · [Security](SECURITY.md) · [Publication allowlist](release/allowlist.json) · [Transfer review](docs/release/transfer.md)
