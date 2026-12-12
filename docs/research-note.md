# Research note: information continuity and admissible portfolio evidence

**Project:** Trade Hub Research · **Status:** Software independently tested; empirical
evidence exploratory or blocked · **Article type:** Technical research note, not
a peer-reviewed publication or claim of investable alpha.

## Abstract

Can the *path* of historical returns add information beyond conventional
cross-sectional momentum? This project specifies information-discreteness (FIP)
signals, portfolio construction and cost-aware accounting before evaluating
them. It separates two distinct questions: whether the **implementation**
correctly enforces the intended financial mathematics, and whether the
**observations** admit a valid historical economic interpretation.

The first question is addressed through independent numerical references and
causal test cases. The second has a different outcome: an exploratory
twelve-industry-portfolio experiment did not establish a positive incremental
FIP effect on its used holdout, while the primary historical-stock study was
blocked before performance reporting because issuer identities and noncash
corporate-action entitlements were unresolved. No profitable strategy or
unbiased stock-level replication is claimed.

**Contribution of the project:** A testable, evidence-gated research workflow
that refuses to turn incomplete historical market records into precise-looking
performance claims. This is a *methodological and software contribution*,
not discovery of a new financial factor.

## 1. Economic hypothesis and information sets

The source hypothesis comes from Da, Gurun and Warachka (2014), who study
whether gradual information arrival produces distinct momentum continuation.
Trade Hub's variants are **adaptations**, not replication of that paper's
stock universe, portfolio sorts or trading assumptions.

Given a formation period of L returns and an optional skip of s sessions,
define price momentum and information discreteness as

\[
M_i=P_{i,d-s}/P_{i,d-s-L}-1,\qquad
ID_i=\operatorname{sign}(M_i)
\frac{n_{i,-}-n_{i,+}}{L}.
\]

Zero-return observations count in L but not in either signed count.
A low ID represents a more continuous move in the momentum direction.
Research decisions use data through decision close d; fills are simulated
at the next supplied close. Rank, history and filing availability must never
depend on later events.

The **incremental hypothesis** concerns matched portfolio returns
\(r_{\mathrm{FIP},t}-r_{\mathrm{Mom},t}\), not the standalone CAGR of a
FIP strategy. The program evaluates the predeclared price specifications
under identical cohorts, time periods and fee scenarios.

## 2. Why portfolio accounting needs a root, not a shortcut

For pre-trade equity \(E_0\), marked existing dollar holdings \(h_i\),
target weights \(w_i\) and one-way fee rate \(c\), the next available
equity must satisfy

\[
E+c\sum_i |Ew_i-h_i|=E_0.
\]

The trading fee depends on target holdings computed **after** the fee is
paid. The fixed-panel simulator therefore solves this implicit equation
rather than treating fees as an unrelated post-processing adjustment.

Let \(g(E)=E+c\lVert Ew-h\rVert_1-E_0\). For any \(E_2>E_1\),
the reverse triangle inequality implies

\[
g(E_2)-g(E_1)\ge (E_2-E_1)(1-c\lVert w\rVert_1).
\]

Consequently, if \(c\lVert w\rVert_1<1\), the residual is strictly
increasing. If liquidation costs are affordable,
\(c\lVert h\rVert_1<E_0\), then \(g(0)<0\) and \(g(E_0)\ge0\).
A unique root exists within \((0,E_0]\) and can be obtained by bisection.
These are **conditions**, not a claim about leveraged broker accounting.

The implementation is tested against a separately constructed share ledger
with SciPy's independent root solver. Minimum-variance and equal-risk-budget
optimisers are checked against analytic cases and independent SciPy solutions.
These tests establish numerical consistency **conditional on the model**,
not the market relevance of an assumed execution price.

## 3. A data-admissibility result: noncash distributions

**Proposition (non-identifiability from incomplete corporate-action fields).**
Suppose the recorded observables at an event are parent close \(P_t\),
reported split ratio \(s_t\) and cash dividend \(D_t\), but the holder
also receives \(q\) shares of a separate distributed security whose
event-day value \(V_t\) is absent from the dataset. With appropriate
share-basis conventions, a one-period gross wealth multiplier may contain

\[
G_t=\frac{s_tP_t+D_t+qV_t}{P_{t-1}}.
\]

Two economically possible histories can have identical recorded
\((P_{t-1},P_t,s_t,D_t)\) yet different \(qV_t\). Their actual wealth
multipliers differ. **Therefore \(G_t\) is not identified by the
recorded fields alone.** More sophisticated backtesting code cannot
uniquely recover the missing entitlement from those observables.

This is a logical data-identifiability argument, not proof that every
vendor's published adjusted price is inaccurate. It applies where the
required economic distribution or issuer chain is not independently
authenticated.

A documented real-world warning is the 4 January 2011 Motorola
reorganisation: Motorola shareholders were allocated Motorola Mobility
shares as well as receiving a reverse split in the continuing company.
The SEC-filed announcement specifies **one Mobility share per eight
original shares** and a **one-for-seven reverse split**. Determining
an actual holder's wealth also requires the applicable entitlement,
share basis, event timing, child-security valuation and any cash in lieu.

Because several selected issuer/action chains in the recovered historical
database were not authenticated, the **original frozen 20-track cohort
was retained and all 126 planned primary accounts were blocked before
performance evaluation**. Removing the problematic names would
quietly change the question and potentially introduce survivorship bias.

## 4. What the empirical work shows—and does not show

| Evidence | Scope | Supported interpretation |
|---|---|---|
| Independent software tests and synthetic experiments | Financial arithmetic, causal timing, optimiser constraints and simulator states | The implemented equations and invariants have been checked against independent references |
| Twelve value-weighted French industry portfolios, 2000–2024 | Exploratory, revised research indices; hypothetical costs and borrow | On the used holdout, neither incremental FIP contrast established a supported positive effect |
| Six-stock revised-provider sensitivity | Deliberately survivor-conditioned and not representative of the market | Negative, statistically uncertain incremental FIP evidence; not a stock-universe replication |
| Original 20-track historical stock protocol | Frozen selection with unresolved issuer and noncash-action evidence | All 126 primary accounts blocked; no primary strategy returns reported |
| FF5 and momentum attribution extension | Post-hoc controls on an already inspected sample | Methodology implemented and tested; **no new independently confirmed empirical result claimed** |

The complete empirical numerical output and original market archives are
not redistributed in this publication pending the established data-rights
review. A reader can reproduce the independent industry-level analysis
using appropriately obtained original archives and the documented commands.
This limitation must be disclosed rather than replaced with invented results.

An adverse or statistically inconclusive result is a valid finding about
the experiment's scope. It does **not** refute stock-level momentum research,
establish that all FIP signals fail, or support substituting a later
high-performing strategy after examining the holdout.

## 5. Attribution and statistical inference

For an account p, the descriptive attribution is

\[
r_{p,t}-r_{f,t}=\alpha_p+\beta_p^\top f_t+\epsilon_{p,t}.
\]

For the matched FIP-minus-momentum account difference, use
\(\Delta r_t=\alpha_{\Delta}+\gamma^\top f_t+u_t\).
The risk-free rate **cancels** from this paired spread and must not be
subtracted twice.

The extended analysis distinguishes the *traditional* French FF3 source
from an FF3-like subset of the FF5 source. In particular, the SMB series
is constructed differently in the two archives. FF5 plus the daily
momentum factor provides a richer, still descriptive exposure check.
QR-based OLS and five-lag Newey–West covariance have separately
specified independent statsmodels oracle tests.

The paired block bootstrap, Holm adjustment and HAC standard errors are
sensitive to dependence, specification selection, costs and calendar
alignment. None undoes historical exploration, rights limitations,
selection effects or the reuse of an inspected holdout. A new
*confirmatory* result would require an independently reserved dataset
and precommitted protocol.

## 6. Inspect and reproduce

**Two-minute code audit:** Read
[mathematics](mathematics.md),
[portfolio engine](../trade_hub/research/engine.py),
[independent numerical references](../tests_research/test_independent_references.py),
[historical acceptance gate](../trade_hub/research/equity/acceptance.py)
and [research status](release/research-status.md).

**Offline verification** requires no credentials or licensed data:

    python -m pytest -q --cov=trade_hub --cov-report=term-missing
    python -m trade_hub.research --synthetic --walk-forward --output results/note-fixed

Use a fresh directory for each run. Read the commit-matched
[CI runs](https://github.com/duchuyduong/trade-hub-research/actions/workflows/research.yml)
for exact Python versions, test counts, source inventories and coverage.

**Empirical replay** is separately documented in
[industry study](industry-study.md) and
[factor-source-correct attribution](factor-attribution.md).
Use the originator's original daily ZIPs, preserve their hashes and the
original account grid, and keep the archives and daily outputs outside Git.
The published prior release and original primary cohort are immutable.

## 7. Boundaries and next falsifiable steps

The fixed-panel model executes at historical adjusted closes as a
research approximation. Industry indices are not directly executable
securities; stock-level historical membership, liquidity, borrow,
terminal payoffs and filing-release timestamps require external evidence.
The local share simulator and restricted paper gateway are separately
tested experimental software, **not** proof of live trading readiness.

The next scientifically meaningful steps are to obtain rights-cleared
factor and industry archives for independent replay; authenticate the
missing stock-level issuer/distribution evidence without changing the
frozen cohort; and then precommit a genuinely untouched confirmation
design with explicit cost, multiple-testing and dependence rules.

Until those gates are satisfied, the strongest supported conclusion is
that the project demonstrates **causal financial modelling, numerical
verification and honest limits of historical inference**, not a new
profitable trading discovery.

## References

- Da, Gurun & Warachka (2014), [Frog in the Pan:
  Continuous Information and Momentum](https://doi.org/10.1093/rfs/hhu003).
- Fama & French (2015), [A Five-Factor Asset Pricing
  Model](https://doi.org/10.1016/j.jfineco.2014.10.010).
- French, [Research Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- Newey & West (1987), [HAC covariance](https://doi.org/10.2307/1913610).
- SEC, [Motorola's 2011 separation
  announcement](https://www.sec.gov/Archives/edgar/data/68505/000110465910060618/a10-22005_1ex99d1.htm).
