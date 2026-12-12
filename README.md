# Trade Hub Research

**Does the path of past returns add information beyond their magnitude?**

Trade Hub Research is a typed Python framework for studying cross-sectional momentum,
information discreteness, short-horizon reversal, risk-based portfolio construction,
and accounting-based signals under explicit data-availability and execution assumptions.
It separates signals, portfolio accounting, market-data quality, statistical inference,
and experimental acceptance. A persistent local paper account converts targets into simulated share orders.
A separate opt-in adapter supports restricted Alpaca paper orders. Live routing is absent.

**Release candidate:** `0.5.0rc1` | **Python:** 3.11-3.13 |
**License:** [MIT](LICENSE) for first-party software and documentation |
**Validation:** [Workflow runs](https://github.com/duchuyduong/trade-hub-research/actions/workflows/research.yml)

## How to evaluate this project

| Start here | What it establishes |
| --- | --- |
| [Research note: evidence-gated FIP](docs/research-note.md) | Hypothesis, self-financing proof, corporate-action non-identifiability, findings and limitations |
| [Architecture and decisions](docs/architecture.md) | Module boundaries and data flow |
| [Acquisition](docs/provider.md) | Scheduled snapshots, restart checkpoints and missing sessions |
| [Session engine and risk](docs/execution.md) | Raw shares, partial fills, limits, stops and account identities |
| [Paper CLI](docs/paper.md) | Replay, trade ledger, operational controls and reports |
| [Broker boundary](docs/broker.md) | Dedicated paper account, reconciliation and unresolved order handling |
| [Optional comparison](docs/backtrader.md) | Separate Backtrader interpreter and matched artificial experiments |
| [Strategy reference](docs/strategy-reference.md) | All 14 price rules, two accounting proxies, signal equations, parameters and allocation rules |
| [Mathematical specification](docs/mathematics.md) | Causal information sets, self-financing portfolios, shrinkage and risk budgeting, statistical inference |
| [Simulation engine](trade_hub/research/engine.py) | Decision-time target weights, next-close execution and exact transaction-fee accounting |
| [Portfolio optimisers](trade_hub/research/allocations.py) | Projected-gradient minimum variance, equal-risk contribution and beta projection |
| [Lifecycle simulator](trade_hub/research/market.py) | Security states, stale prices, terminal settlements, capacity and short borrowing |
| [Corporate actions](trade_hub/data/corporate_actions.py) and [acceptance](trade_hub/research/equity/acceptance.py) | Reinvested distributions, session gaps and the evidence required before evaluation |
| [Filing vintages](trade_hub/research/fundamentals.py) | Public availability, restatements and accrual definitions |
| [Post-hoc factor attribution](docs/factor-attribution.md) | Source-separated traditional FF3 / FF5 controls, paired FIP-minus-momentum attribution and independent regression oracles |
| [Statistical validation](trade_hub/research/validation.py) and [FF3](trade_hub/research/factor_model.py) | Rolling selection, paired inference, Holm families and HAC errors |
| [Independent references](tests_research/test_independent_references.py) | SciPy optimisation and root checks, statsmodels and manual accounts |
| [Validation tests](tests_research/) | Independent share-ledger and analytical references, temporal invariants, edge cases and provider tests |
| [Recovery and research status](docs/release/research-status.md) | Recovered historical prices, blocked primary hypotheses and limitations |
| [Reproducibility record](docs/release/verification.md) | Exact tested environment and original release-candidate evidence |

## Research questions

The principal empirical question is whether **information continuity adds value to
cross-sectional momentum** after transaction costs, exposure differences and
out-of-sample evaluation. Additional hypotheses examine covariance-based portfolio
selection, risk decomposition and accrual-based cross-sectional signals. Strategies
are specified before evaluation; unfavorable results and failed data-acceptance
decisions are not removed.

## Reproduce the software

The commands below require **no live provider credential or private dataset**.
Use an isolated environment, from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-research.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q --cov=trade_hub --cov-report=term-missing
python -m trade_hub.research --synthetic --walk-forward --output results/review-fixed
python -m trade_hub.research.lifecycle --synthetic --output results/review-lifecycle
```

On a fresh output directory, both experiments emit a manifest and results files
with reproducibility identifiers. **Synthetic experiments validate mechanics only**,
not economic profitability. Re-run with a *new* output directory if prior results
already exist.

The published **0.5.0rc1** baseline passed **272 maintained tests** on each of
Python 3.11, 3.12 and 3.13, with **87.23% combined coverage**. These are
software-verification results, not evidence of historical investment performance.
For later changes on `main`, use the latest commit-specific job results in
[GitHub Actions](https://github.com/duchuyduong/trade-hub-research/actions/workflows/research.yml).

## Run a local paper session

After installation, run this artificial example without any API credentials.

```sh
work=$(mktemp -d)
trade-hub-paper demo "$work/account.db" --output "$work/first"
trade-hub-paper inspect "$work/account.db"
trade-hub-paper replay "$work/account.db" --output "$work/second"
diff -r "$work/first" "$work/second"
```

Inspect transactions.csv for a next-session partial fill and its completion.
The replay verifies each stored receipt without transmitting orders. The external
paper adapter has offline contract tests only. No brokerage account is required.

## Architecture at a glance

```text
Validated inputs --> Causal signals --> Portfolio allocation --> Simulation
      |                 |                     |                  |
  price/action      formation date       weights, constraints    fees/borrow,
  provenance        and availability     risk and exposure       cash, orders
      +----------------------+------------------+-------------------+
                             |
                    Validation and inference
             accounting oracles, walk-forward,
             block bootstrap, Holm, FF3/HAC
                             |
                    Provenance and audit
             code/input/config hashes, outcomes,
                blocked studies and failed runs
```

The two original research simulators retain **different contracts**. The fixed-panel engine consumes a
complete total-return wealth index and trades hypothetical fractional units;
the lifecycle engine requires explicitly supplied states, membership, borrow,
liquidity and terminal-event information. Neither models a complete prime broker
or guarantees execution at historical auction prices. See
[research methodology](docs/research.md), [lifecycle contract](docs/lifecycle.md),
and [historical data contract](docs/data-migration.md).

## Research scope and evidence

The independently reproduced industry-portfolio study and the separate
survivor-conditioned equity sensitivity are exploratory research exercises.
Neither establishes an investable strategy or a positive incremental FIP effect.

The historical equity recovery includes read-only provenance and data-quality
controls. The original predeclared stock study is **not presented as performance
evidence**, because some historical issuer identities and corporate-action
entitlements remain unauthenticated. Its fixed selection and acceptance
decisions are retained in the detailed [research status](docs/release/research-status.md)
and [machine-readable registry](release/blocked-primary.json).

Historical membership, original filing availability, noncash distributions,
borrow and executable prices require independent evidence before stronger
empirical conclusions are warranted. Raw provider data and private daily
outputs are not redistributed. See the [original protocol](docs/historical-equity-protocol.md),
[release review](docs/release/pr6-review.md) and
[publication criteria](docs/release-checklist.md) for the full evidence boundary.

## Data, contributions and licence

All source-controlled examples are artificial or documentation-only. This
repository does **not** include raw market datasets, MariaDB or Parquet
snapshots, provider payloads, confidential credentials, unapproved numerical
research outputs, or the development repository's historical Git objects.

The first-party source and documentation are offered under the
[MIT License](LICENSE). Dependencies and third-party datasets retain their own
licences and usage restrictions; see [third-party notices](THIRD_PARTY_NOTICES.md)
and [licensing scope](docs/licensing.md). Version 0.5.0rc1 is a source-only software prerelease. No live execution is supported.

[Contribution guide](CONTRIBUTING.md) | [Security](SECURITY.md) |
[Publication policy](docs/release/transfer.md)
