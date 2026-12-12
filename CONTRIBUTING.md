# Contributing

Read [mathematics](docs/mathematics.md), [research methodology](docs/research.md), [data migration](docs/data-migration.md), [security policy](SECURITY.md) and [release gates](docs/release-checklist.md). First-party source is offered under the MIT License (see LICENSE); contributions must meet the project's attribution, security and licence requirements. Third-party code and data remain subject to their own terms.

Use Python 3.11–3.13 and the hash-locked environment. Run the full maintained suite, Ruff/format, mypy, Bandit, dependency audit, package builds and both artificial experiment suites. CI performs these checks with no historical data or provider credential. Tests use temporary local SQLite/Parquet and a disposable Unix-socket peer; external network sockets are disabled.

A quantitative change needs an independent calculation and temporal/accounting invariants. Do not add strategies or tune parameters on used holdouts. Preserve negative outcomes and all failed trials. The original primary cohort remains blocked until authenticated identities/actions and required point-in-time inputs exist; do not remove names to manufacture completeness. Keep fixed wealth-unit accounting separate from raw-share/broker feasibility.

Add only explicitly approved files to the publication allowlist. Never bundle raw data, generated daily outputs, credential-bearing URLs, vendor copies or original Git history. Refresh per-file hashes after authorized changes and independently scan the entire new history. Licensing, empirical-output redistribution, visibility changes and public releases remain owner decisions.
