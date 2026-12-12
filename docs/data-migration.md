# Read-only recovery and historical-data contracts

The recovered MariaDB schema has **no `adjusted_close` column** in `DailyAdjustedData`. Earlier migration notes inferred that column from legacy query code; that assumption was wrong. Never issue the former illustrative adjusted-close export query against this recovery. Exact raw OHLCV, `dividend_amount`, `split_coefficient`, dates, symbols and source primary keys must be retained before deriving returns.

## Source protection and identity

`trade_hub.data.recovery` connects only through an explicitly supplied Unix socket. Before reading application tables it starts a REPEATABLE READ, READ ONLY consistent transaction and independently compares `@@datadir`, `@@socket`, server family, selected database, transaction isolation, active transaction and session read-only status with the supplied identity. All ten tables must be InnoDB, with a single unambiguous primary key. The connection always rolls back and closes; no source mutation interface or resume into a different vintage exists. Global server read-only was **off** in this recovery; application enforcement is therefore essential. No write attempt was used to test the guard.

Use only the verified recovery instance specified by the owner. Never point a migration at the original XAMPP directory, mutate the recovery/backup, run legacy insertion/deletion scripts, or supply a real credential in CI. An optional password is read from `TRADEHUB_RECOVERY_PASSWORD` in the caller environment; its value is never written into a receipt. The socket-authenticated local recovery required no password value in this execution.

## Exact private export

```sh
python -m trade_hub.data.recovery \
  --socket /absolute/path/to/verified-recovery.sock \
  --expected-datadir /absolute/path/to/verified-recovery-datadir \
  --database stocks_data --batch-rows 50000 \
  --output results/recovery-snapshot
python -m trade_hub.data.recovery_audit \
  --snapshot results/recovery-snapshot --output results/recovery-audit
python -m trade_hub.data.reconstructed \
  --audit results/recovery-audit --output results/reconstructed-tracks
```

Every output directory must be new. Failures retain their receipts and partial evidence. All tables share one source snapshot; keyset batches (`PK > previous`, ordered PK, SQL LIMIT) bound client reads to 50,000 rows by default. Exact DECIMAL(24,10) maps to Arrow decimal128, DATE to date32, integer IDs to int64. Raw numeric values never pass through binary floats. Compressed Parquet parts retain every source column; receipts record schema, primary keys, row counts, first/last keys, SHA-256 per part, and independent server counts/sums/date bounds. Empty tables have explicit zero-row receipts. The exporter saves the exact executed exporter module alongside its hash. A dropped connection fails the vintage rather than retrying inconsistently.

The local audit verifies all part hashes/row metadata and independently recomputes every numeric server control. DuckDB uses a 512 MB analytical memory budget, two workers and private disk spill; that budget is **not** a hard bound on Python/process RSS. It scans the whole export without loading the 17.9m-row database into pandas. It records all field null/zero/negative counts and numeric minima/maxima, natural-key duplicates and conflicting financial payloads, symbol aliases/orphans, raw rejection reasons, exchange-calendar coverage, zero volume, corporate actions, gaps and extreme changes. Threshold flags are diagnostics, not permission to erase extreme returns.

Daily conflicting keys are quarantined in full; exact identical payload copies may be explicitly coalesced using minimum source PK. Invalid OHLC/actions/volume are preserved in raw Parquet and rejected from derived data. Zero volume remains observable and prevents a lifecycle fill. Unknown/zero financial values are not silently reclassified as genuine economic zero or inferred release dates. Raw tables, reference payloads, per-security series and daily portfolios remain private under ignored `results/` (local root permissions 0700); Parquet/Arrow/Feather files are ignored and flagged by the publication scanner. Hashes identify bytes, not licences or truth.

## Return and identity contract

For contiguous exchange sessions and a cash dividend **per post-split share**, forward gross wealth is `S_t * (C_t + D_t) / C_(t-1)`. Split-only gross return is `S_t * C_t / C_(t-1)`. Reinvestment is at the ex-date close, before taxes/withholding. This is a source-convention cash/split reconstruction, not a guarantee that spin-offs, rights, mergers and other noncash distributions are complete. An independent Decimal share ledger checks the formula. Exact stored coefficients such as AAPL's `7.000007` are flagged and retained, never silently rounded to 7.

The independent XNYS calendar includes exceptional closures. Unknown intervening sessions invalidate a daily return; segmented wealth restarts at 100 with a distinct segment ID. Never concatenate those segments into a continuous investment account. Off-calendar observations or unusable wealth block the full derived export rather than disappearing in an inner join. Exact raw decimals remain alongside derived float64 values. First-row actions are metadata; a pre-entry position is never invented.

Symbols are **legacy tracks**, not verified issuer IDs. Invalid IPO dates, current sectors/market caps and fiscal period ends cannot establish historical eligibility, classifications or public availability. Do not infer listing/delisting/halts from first/last/missing rows, manufacture terminal payoffs or filter a cohort on later survival. Current adjusted references are revised vintages and cannot reconstruct historical publication/availability.

## Frozen cohort and empirical gate

```sh
python -m trade_hub.research.equity.dataset cohort \
  --audit results/recovery-audit --output results/cohort
python -m trade_hub.research.equity.dataset panel \
  --audit results/recovery-audit --cohort results/cohort --output results/panel
```

Selection uses only the final 252 sessions of 2004, requiring complete valid calibration data, ranking mean raw close × volume and breaking ties by symbol. No later availability or return enters the selection. A missing selected track blocks the panel; no replacement is allowed. Prices for the small frozen cohort alone enter pandas; the full database stays out of core.

Independently compare source actions/forward wealth to privately acquired reference files. The reference adapter distinguishes split-adjusted quotes/dividends from backward-adjusted closes. A split effective during an exceptional closure maps to the next observed reference session with an explicit flag; no missing price is filled. Use `acceptance.assess` / its CLI to bind the exact panel and comparison hashes. `study` requires that receipt **before evaluating any strategy**; unresolved action/coverage conflicts block all planned accounts. Passing permits only explicitly conditional exploratory research, not issuer/survivorship/licensing certification. The recovered 20-name primary cohort failed this gate; see [the findings](release/research-status.md).

The lifecycle adapter supports only a complete observed cohort under explicit hypothetical states/borrow assumptions. An observed positive bar is not a verified listing or intraday executable quote. A true dynamic point-in-time US universe still requires independently verified stable IDs, membership/state histories, terminal events, dollar-volume units and historical borrow. The fixed engine and lifecycle engine remain distinct. No empirical STA/SNOA account runs without verified availability timestamps and normalized filing units; the existing `Filing`/`FilingBook` contract rejects fabricated fiscal-end availability.

## Reproduce the bounded vendor sensitivity

Read the frozen [primary protocol](historical-equity-protocol.md) and [amendment](historical-equity-amendment.md) first. Reference acquisition is explicit, external and separate from offline tests. The private reference receipts contain the fixed Yahoo chart URLs, UTC retrieval times, raw hashes and acquisition script. Those public endpoints required no credential or authentication bypass; provider data rights remain unapproved for redistribution. The checked-in parser never fetches implicitly.

```sh
python -m trade_hub.research.equity.references \
  --snapshot results/recovery-snapshot --references results/adjusted-references \
  --output results/reference-validation
python -m trade_hub.research.equity.dataset references \
  --audit results/recovery-audit --references results/adjusted-references \
  --output results/vendor-panels
python -m trade_hub.research.equity.acceptance \
  --panel results/vendor-panels/source --comparisons results/reference-validation \
  --protocol docs/historical-equity-amendment.md --study-role vendor_sensitivity_source --output results/source-acceptance
python -m trade_hub.research.equity.study \
  --panel results/vendor-panels/source --factors results/audit-inputs/factors.zip \
  --acceptance results/source-acceptance/acceptance.json \
  --protocol docs/historical-equity-amendment.md --vendor-sensitivity \
  --output results/equity-source-study
python -m trade_hub.research.equity.figures \
  --study results/equity-source-study --output results/equity-source-figures
```

Repeat acceptance/study/figures with the fixed `reference` panel and `vendor_sensitivity_reference` role. Preserve every run and failed attempt. Full-period outcomes overlap development/holdout and are descriptive. The already-used industry holdout stays a separate experiment. No source database write or provider call occurs in a research engine or default test.

## Candidate acceptance version

The fresh-history candidate uses version-two acceptance. Run `acceptance` again with the exact frozen `--protocol`; old receipts are not implicitly promoted. Assessment binds the exact panel returns and raw dollar volume to each per-session comparison. Execution rechecks all parent hashes, role, protocol and the frozen period set before any strategy. Revalidation cannot repair missing noncash distributions or authorize the blocked primary accounts. No historical input or original result is changed by this receipt upgrade.
