# Third-party dependency and attribution review

No third-party source tree, dependency wheel, tool binary, market dataset or academic PDF is bundled in this repository. Dependencies are installed separately from the exact hash lock. Their licences remain their respective owners' licences. The project's MIT License covers first-party code and documentation only, not upstream dependencies, datasets or copied binaries.

The [machine-readable inventory](release/dependency-licenses.json) records 82 locked installed distributions, their available licence metadata, project references and hashes of notice/licence files. Eighty installed distributions provided such files. For the two wheels without installed notices, the source archives were independently matched to the lock by SHA-256. The inventory records each archive and its embedded notice digest.

- [packageurl-python 0.17.6](https://pypi.org/project/packageurl-python/0.17.6/#files) includes `mit.LICENSE`, MIT, Copyright (c) the purl authors.
- [pyluach 2.3.0](https://pypi.org/project/pyluach/2.3.0/#files) includes `license.txt`, MIT, Copyright (c) 2014 Meir S. List.

This distribution references the packages by name and hash only. It contains no copies or substantial portions of either package requiring their permission notices. Anyone shipping copies must preserve the relevant upstream copyright and permission notices and review the actual artifacts. Installation alone gives no blanket binary redistribution clearance. Metadata is evidence, not a legal determination or full cross-platform binary review.

| Component | Evidence / requirement to review |
|---|---|
| numpy, pandas, scipy, statsmodels | BSD-family primary licences; NumPy/SciPy binary notice bundles include additional components and platform-specific obligations. Preserve applicable notices if redistributing them. |
| aiohttp | Installed metadata declares Apache-2.0 AND MIT; preserve the applicable licence/notice material when redistributing covered copies. |
| PyMySQL, DuckDB | MIT metadata / licence classifiers; retain applicable copyright and permission notices for redistributed copies. |
| PyArrow, exchange-calendars | Apache-2.0 metadata; review licence/notice and any bundled-component obligations before binary redistribution. |
| matplotlib | Its own PSF-derived licence/notice bundle; fonts and other bundled components require their own review if copied. |
| Hypothesis | MPL-2.0 test dependency; no Hypothesis source is copied or modified here. Review covered-file obligations before redistributing modified copies. |
| Other locked tooling | Full inventory includes typing, test, build and audit dependencies. No blanket licence-compatibility conclusion is made from classifiers alone. |
| GitHub Actions | Only remote pinned references are used. Their source is not vendored; their own licences and GitHub service terms remain separate. |
| Gitleaks / GitHub CLI | External audit tools only. Publisher checksums are verified; binaries are kept outside this repository. No scanner licence grant is applied to project code. |
| Legacy Backtrader | Original history contains GPLv3 vendor material. No Backtrader source or dependency is transferred. Exact nontrivial source-overlap checks found no matches in maintained modules, subject to the limitations in the ownership review. |

Academic equations and research designs are cited in [the mathematical specification](docs/mathematics.md). References are links and bibliographic attribution, not copied papers or an exact-replication claim. Provider datasets and empirical aggregate rights are separate from code licences.

Primary references checked during review: [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository), [Python packaging licence metadata guidance](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/), [Hypothesis licence](https://raw.githubusercontent.com/HypothesisWorks/hypothesis/master/LICENSE.txt), and [Backtrader licence](https://raw.githubusercontent.com/mementum/backtrader/master/LICENSE). No licence text is reproduced here.

## Optional comparison environment

The [Backtrader guide](docs/backtrader.md) records the isolated wheel, hash and GPLv3+ boundary. The standalone consumer is original MIT source outside both Python distributions. The optional external interpreter and Backtrader are excluded from the 82-distribution core lock. The Alpaca adapter uses standard-library HTTP and references an external service. No SDK, feed rights or brokerage account access is included.
