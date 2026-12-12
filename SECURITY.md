# Security scope

Do not put credentials, raw data, provider URLs containing keys or private database identities into logs, issues or commits. Report suspected exposure privately to the owner. Use private vulnerability reporting where enabled. Never post an exploit or credential in a public issue.

The platform uses environment-supplied provider credentials, bounded cancellable HTTP, redirect refusal, paced workers, immutable observed vintages, digest verification and transactional local writes. Recovery uses an explicitly checked Unix socket/data directory and a READ ONLY consistent transaction; no source mutation operation is part of the pipeline. Tests and default CI never use the real database or a real credential.

Acceptance v2 rechecks exact prices/liquidity, parent comparison files, role and protocol before strategy evaluation. Legacy/unbound receipts, changed parents and mismatched study periods are rejected. Local hashes do not authenticate providers, historic issuer continuity, licences or an operator who deliberately replaces all data and receipts. The software does not encrypt private files or model broker margin/financing guarantees.

The original private history remains elsewhere and has unresolved exposure findings. It is not copied, remediated, rotated or made safe by this fresh repository. Run the project publication scanner on the current tree and full new history, and Gitleaks with redaction on all commits. Never suppress a real finding to make a release pass. Verify a single new root with no original parent/alternates, and re-scan all later commits.

A clean scan is evidence within stated detector coverage, not proof of absent secrets or permission to publish. The owner authorised MIT for first-party materials and conditional publication of this source release only. Data rights and collaborator access remain separate. The precise file allowlist is [here](release/allowlist.json); [the release checklist](docs/release-checklist.md) distinguishes software acceptance from blocked empirical work.
