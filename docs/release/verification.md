# Reproducing release checks

Match the desired revision to its [workflow run](https://github.com/duchuyduong/trade-hub-research/actions/workflows/research.yml). The [original candidate](https://github.com/duchuyduong/trade-hub-research/actions/runs/48971512449), [documentation review](https://github.com/duchuyduong/trade-hub-research/actions/runs/48993043340) and [documentation merge](https://github.com/duchuyduong/trade-hub-research/actions/runs/48995119805) precede final release validation. Historical counts below refer to their stated revisions.

Use a full checkout with all branches. Follow the [installation instructions](../../README.md), then repeat the [workflow](../../.github/workflows/research.yml) on each supported interpreter. For the publication checks run

```sh
git fsck --full
python scripts/verify_allowlist.py --history
python scripts/audit_release.py --tree HEAD
python scripts/audit_release.py --history
gitleaks git . --log-opts="--all" --redact --no-banner
```

A source archive alone cannot demonstrate history integrity. Compare the installed wheel's Python files byte for byte with the allowlisted package paths. Inspect the source distribution for extra files beyond the reviewed tree and generated packaging metadata. Keep builds and run receipts outside version control. Remote logs and artifacts have finite retention.

## Historical private candidate record

The original baseline at `4284b65` had 184 maintained tests and successful Research validation CI. That evidence belongs to the original repository. The candidate adds acceptance/provenance rejection tests and retains the underlying mathematical/accounting expectations. No legacy failure is relabelled as passing.

Actual candidate evidence is recorded separately as work completes: full supported-interpreter suites with the unchanged 84% combined coverage gate; Ruff/format/mypy; Bandit/advisory checks; pinned dependency installation; wheel/sdist contents and installed-wheel source identity; deterministic artificial fixed/rolling and lifecycle experiments; private exact-input reproductions without holdout tuning; current-tree and whole-new-history scans; and original-state invariance checks. No check may be inferred passed merely from this list.

The first candidate suite passed 194 tests on Python 3.12.7 with 85.05% combined coverage. Ten new acceptance-integrity tests passed. A pre-Git directory scan with publisher-checksummed Gitleaks v8.30.1 found zero findings. These are intermediate observations, not final-head CI or full-history clearance.

Final counts, versions, source/input hashes, exceptions, retained failures and remote job conclusions are recorded in the owner-held release evidence and the delivery report after observation. Reproduction may require legally accessible private inputs outside this repository; default CI uses artificial fixtures only. Clean history has no source Git ancestry. No public release, data redistribution or licence grant is approved by this record.

## Local candidate observations before private transfer approval

The final source passed **211 tests** on each fresh hash-locked environment: Python 3.11.2 (32.59 s), 3.12.7 (42.53 s), and 3.13.9 (32.19 s). Combined statement/branch coverage on 3.12 is **85.05%**, above the unchanged 84% gate. The additional tests cover gate provenance and publication inventory rejection; numerical expectations were not weakened. Ruff/format and mypy (30 source/script files) pass. Actionlint reports no workflow findings. The dependency advisory query found no known vulnerabilities in the lock. Runtime varies with concurrent verification and is not a performance benchmark.

New version-two assessment keeps the original primary blocked with all 20 tracks and five unresolved action cases, while the same six-stock source/reference panels remain conditional exploratory inputs. Reproduction on the exact original private input bytes matched all 252 fixed accounts, 252 lifecycle scenarios, factor/HAC rows, inference and every development-only trial **exactly**. The two artificial fixed/rolling experiments and two artificial lifecycle experiments likewise have identical account summaries. No source input, original result, parameter or negative finding was changed. These private daily outputs remain outside the repository.

Intermediate failures are retained: the first Python 3.11 test attempt ran before its dependency installation finished and could not import pytest; it was re-run after a successful locked installation. Initial mypy found a tuple-type annotation issue in the new role guard; it was corrected. Bandit flagged fixed argument-array Git invocations; narrowly scoped annotations document their reviewed read-only use. No real credential or database connection was used. Original repository invariance, final package inspection, approval/history scans and new remote CI are recorded in the delivered final evidence after observation; they are not implied by the earlier baseline workflow.

A pre-approval inventory draft incorrectly treated every directory named `data` as a runtime path. The independent source-file count exposed the omission of the maintained `trade_hub/data` namespace. Runtime ignores now apply to root data directories only; an added rejection regression protects package namespaces. The incomplete draft is retained in private evidence and was never committed, approved or transferred. The final proposed file set contains all 27 maintained package modules.

## Platform candidate

In addition to the existing suite, CI checks the [installed distributions](../../scripts/verify_distribution.py) and runs an isolated local paper demo and replay. Verify that daily reports, transaction records, manifests and the final receipt match exactly. The separate [Backtrader check](../backtrader.md) requires its own environment and stays outside default tests. The broker transport tests are entirely artificial. An authenticated test would require a dedicated operator-approved account.
