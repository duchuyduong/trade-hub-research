# Strategy reference: hypotheses, signals and portfolio rules

This guide describes the maintained implementations rather than idealised
strategies with similar names. It is intended to be read beside
[`target_weights`](../trade_hub/research/engine.py),
[`allocations.py`](../trade_hub/research/allocations.py) and the
[mathematical specification](mathematics.md). No strategy here is a claim
of investable alpha or an exact reproduction of its cited academic paper.

## Common information set and execution

The input `P_{i,t}` is a **positive, complete total-return wealth index** for
security `i` at session `t`, not automatically an executable share price.
For a decision after close `d`, formation length `L` and skip `s`, the
strategy observes `L+1` closes through `d-s`, obtaining exactly `L`
daily returns. Formation return is:

```text
M_i = P[i, d - s] / P[i, d - s - L] - 1
```

A signal formed after close `d` is not filled before close `d+1`. The
simulation's previous holdings earn the fill-day return; newly filled exposure
first earns the *following* close-to-close return. Fractional wealth units
are rebalanced, trading fees are deducted, and short borrow accrues separately.
The signal helper returns zero before warm-up (except buy-and-hold).
The fixed simulator rejects an early start, nonpositive or incomplete marks,
duplicate IDs and unordered or duplicate dates. It requires one prior bar
for buy-and-hold and L+s+1 otherwise. The default suite reserves 274 for all.
Rebalance at the first evaluation close and every declared interval thereafter,
except for the single entry benchmark. Each evaluation segment starts in cash.

For every fixed rule, the suite charges 0, 5 or 20 basis points per dollar
traded, including entry. Borrow costs 100 annual basis points on prior short
notional divided over 252 sessions. Cash and financing rates are zero.
The engine bisects the [post-fee equity equation](mathematics.md) 60 times
for positive fees. Insolvency or unaffordable liquidation raises an error.
Last marks incur no forced exit fee. The rolling exercise uses 5 bps.

`Strategy(kind, lookback=252, skip=21, holdings=5, rebalance=21)` is the
default specification; `lookback`, `skip` and `rebalance` are **trading
sessions**. The stored `holdings` cap applies to the ranking strategies,
not to long-only optimisation over all assets. Strategies use the same
historical prices and chronological evaluation conventions.

For N names and cap H, two-sided momentum and reversal use k=min(H, floor(N/2)).
They take the first and last k of one descending score list and stay in cash
for k=0 or a constant score. Single-sided momentum and low volatility take
min(H,N) even on ties. Stable sorts preserve column order, including the
tail for shorts. Fixed validation and CSV import sort IDs. Direct callers
of the signal or tape API supply the order. All single sleeves divide one
unit of gross exposure equally among selected names.

## Fixed-panel strategies: 14 predeclared specifications

| Code / rule | Formation and selection | Target weights and practical interpretation |
| --- | --- | --- |
| `buy_hold` | No ranking signal | Equal weights across all columns at entry, then drift; never rebalances. Baseline for the *same supplied cohort*, not a market index. |
| `momentum` | Rank by `M_i` descending | Long top `k`, short bottom `k`; `+1/(2k)` and `-1/(2k)`. Gross exposure 1, dollar neutral at rebalance, otherwise cash if fewer than two names or a flat cross-section. |
| `momentum_long` | Rank `M_i` descending | Long top `holdings`, equally weighted; no positivity requirement. |
| `momentum_short` | Rank `M_i` ascending | Short weakest `holdings`, equally weighted; no negativity requirement. Hypothetical short availability. |
| `fip_long` | Positive `M_i`, negative information discreteness, smallest score first | Long eligible names equally; otherwise cash. Tests positive, comparatively continuous prior gains. |
| `fip_short` | Negative `M_i`, negative information discreteness, smallest score first | Short eligible names equally; otherwise cash. Tests negative, comparatively continuous prior losses. |
| `fip_combined` | Apply both FIP filters to distinct long/short candidates | 50% long and 50% short gross; **if either sleeve has no eligible names, hold cash**. |
| `fip_momentum` | For eligible FIP names, combine within-universe percentile ranks of discreteness and signed momentum magnitude | Long and short ranked candidate sleeves, equal gross weights; differs from `fip_combined` only when combined ranks change selections. |
| `mean_reversion` | Rank by `-M_i` | Long lowest recent returns, short highest; five-session formation and five-session rebalance in the default study. Not an overnight trade. |
| `trend` | Choose all securities with `M_i > 0` | Equal long weights across positive-trend names; otherwise cash. A price-trend proxy, not futures time-series momentum with volatility targeting. |
| `low_volatility` | Rank sample daily volatility, `ddof=1`, ascending | Long the `holdings` lowest-volatility securities, equally weighted. No covariance optimisation. |
| `minimum_variance` | Estimate regularised covariance `C` | Solve `min(w' C w)` subject to `w>=0`, `sum(w)=1`. Uses projected gradient. |
| `risk_parity` | Estimate the same regularised covariance | Solve for positive weights with approximately equal `w_i (Cw)_i` risk contributions, normalised to sum 1. Uses cyclic coordinate minimisation. |
| `beta_neutral_momentum` | Start from the momentum long/short ranking | Project weights onto zero-dollar and zero-estimated-beta constraints, then scale gross to 1. Beta uses an *equal-weight in-universe proxy*, not SPY; neutrality can drift out of sample. |

The `momentum`, FIP, beta-neutral momentum and baseline strategies use
default `L=252`, `s=21`, `rebalance=21`. Overrides used in
[`strategies()`](../trade_hub/research/__main__.py):

| Variant | Lookback | Skip | Rebalance |
| --- | ---: | ---: | ---: |
| Mean reversion | 5 | 0 | 5 |
| Trend following | 126 | 0 | 21 |
| Low volatility | 63 | 0 | 21 |
| Minimum variance | 126 | 0 | 21 |
| Risk parity | 126 | 0 | 21 |

All other defaults are from `Strategy`; equity lifecycle runs reuse the
price specifications but a *different, capacity-constrained execution model*.

### Information discreteness and the FIP variants

Define `n_+` and `n_-` as counts of strictly positive and strictly
negative daily simple returns during formation. Zero returns are counted in
`L` but in neither sign count:

```text
ID_i = sign(M_i) * (n_- - n_+) / L
```

FIP variants filter for `ID_i < 0`, then apply the stated positive/negative
formation return restrictions. The combined rank variant uses an equal-rank
sum of continuity and directional return strength. Compute average ranks on **all N columns before filtering**.
With R the ascending rank divided by N, minimise R(ID)+R(-M) for longs
and R(ID)+R(M) for shorts. Stable sorting breaks ties in the resulting sums.
Each sleeve takes up to H independently. In both paired variants a missing
side cancels the trade target, and each nonempty side otherwise divides
0.5 by its own count. An empty single sleeve targets cash.
These are explicit adaptations of the information-continuity hypothesis in
Da, Gurun and Warachka (2014); they do not reproduce its original universe,
sorts, holding periods or implementation verbatim.

### Covariance and optimisation assumptions

Optimisers use daily simple returns without annualising the covariance. Let `S` be sample covariance with `ddof=1` and `D=diag(S)`.
The code uses `C=0.8*S+0.2*D+epsilon*I`, where the ridge `epsilon`
equals 1e-8 times the larger of mean diagonal variance and 1e-16.
Both solvers divide C by its largest eigenvalue. Minimum variance stops at
maximum coordinate change below 1e-10 within 20,000 steps. ERC requires
maximum absolute error below 1e-9 in fractional variance budgets within
5,000 sweeps. Exhaustion raises an error. Neither silently changes model. The 20% shrinkage intensity is
fixed, **not** statistically estimated in the sense of Ledoit-Wolf.
Minimum variance and equal risk contribution are long-only; neither
uses estimated expected returns.

Estimated beta-neutral momentum projects a raw signed vector `w` using:

```text
A = [ones(N); estimated_betas]
w_projected = w - A.T @ pinv(A @ A.T) @ (A @ w)
```

For m the daily cross-sectional mean, beta is the centred regression slope
of each asset on m over the same L returns. Centred market sum of squares
at most 1e-16 or projected gross below 1e-10 implies cash. A normalised
constraint residual above 1e-7 raises an error. It may change the
direction of a selected security or create weights outside the original
top/bottom set. The constraint is imposed *at rebalance* against an estimated
internal benchmark; not against all future market exposures.

## Additional lifecycle-only accounting hypotheses

`STA` and `SNOA` are **proxies** derived from consistently normalised
annual financial statements. Their code lives in
[`fundamentals.py`](../trade_hub/research/fundamentals.py) and is invoked
only with a verified, timezone-aware public-availability timestamp.
The signal goes long the lower score and short the higher score when
there are sufficient eligible filings; it does not treat fiscal period end
or a provider download time as historical publication.

- **STA-like accruals:** change in noncash working capital less current
  depreciation, scaled by average assets.
- **SNOA-like accruals:** operating assets less operating liabilities,
  scaled by **current-period total assets**.

With A total assets, B total liabilities, C cash plus short-term investments,
and W = current assets − C − current liabilities + current debt + tax payable,

```text
STA  = (W[t] - W[t-1] - depreciation[t]) / ((A[t] + A[t-1]) / 2)
SNOA = (A[t] - C[t] - B[t] + total_debt[t]) / A[t]
```

STA tests whether earnings with greater noncash accruals reverse.
SNOA tests whether accumulated operating investment signals overvaluation.
Both use the newest vintage for each fiscal end public by **00:00 UTC
inclusive** on the decision date. The latest two ends must be 300–430 days
apart and the latest at most 550 calendar days old. Missing or stale pairs
drop out, even for SNOA. Invalid statements and duplicate vintages raise.
Units and currency must be reconciled upstream. The proxies simplify the
papers' definitions, including SNOA's denominator and cash coverage.

Every 21 sessions the lifecycle suite ranks ascending by score, breaking ties
by ID. With N scored names, k=min(5, floor(N/2)), the first k receive +0.5/k
and last k −0.5/k. Zero k or a flat ranking targets cash. The price lookback
and skip do not generate either score. One prior active mark is required,
plus the common liquidity and membership screens.

### Lifecycle execution for all sixteen rules

The [tape engine](../trade_hub/research/market.py) screens prior members for
the required consecutive marks and at least 100,000 dollars lagged mean dollar
volume (at least five observations over 20 sessions). Base trading, impact
and annual borrow rates are 5/20/100 bps at 2% participation. The low-cost
case uses 0/0/0 at 10%, stress uses 20/100/500 at 0.5%. Impact multiplies
the square root of absolute fill divided by lagged mean dollar volume.
Capacity uses the smaller of that mean and realised volume. The gross
target limit is one. Halts, recalls and partial fills can leave exposures
even when the target is cash. See the [state contract](lifecycle.md).

### Economic interpretation and verification

Momentum decomposes winner persistence and loser persistence against passive
cohort drift. The two FIP sleeves ask whether gradual moves persist, their
spread reduces common dollar exposure, and the rank blend tests the additional
role of move size. The beta projection tests sensitivity to common market risk.
Short reversal tests temporary price pressure (Lehmann, 1990), while absolute
trend tests persistence within a name (Moskowitz, Ooi and Pedersen, 2012).
Low volatility tests defensive selection (Blitz and van Vliet, 2007).
Minimum variance allows diversification through correlations (Markowitz,
1952). ERC instead distributes variance budgets to limit risk concentration
([Maillard, Roncalli and Teïletche, 2010](https://doi.org/10.3905/jpm.2010.36.4.060)).
Short windows, estimated covariance and the supplied universe limit inference.

[Signal fixtures](../tests_research/test_audit_regressions.py) and
[engine tests](../tests_research/test_engine.py) check signs, timing and selection.
[Independent references](../tests_research/test_independent_references.py)
compare all 14 ledgers with share accounting and Brent roots, reusing signals.
[Allocation and inference tests](../tests_research/test_allocations_validation.py)
check optimiser constraints, beta projection and resampling.
[Lifecycle tests](../tests_research/test_market.py) check both accrual equations,
restatements and execution states.

The original recovered financial records lack authenticated release
timestamps and consistent unit histories, so **no historical accounting
strategy performance has been certified**. Synthetic fixtures test
the implementation, not economic effectiveness.

## Results, controls and limitations

The fixed-panel simulator solves its post-cost equity equation rather than
pretending pre-fee weights are free to implement. It records equity, cash,
signed trades, turnover, costs and gross/net exposure; the separate dynamic
engine additionally reports stale holdings, borrow recalls, capacity constraints
and explicitly supplied terminal events. A separate share-ledger checks daily
bookkeeping; it is not an independently executed brokerage simulator.
Factor diagnostics (FF3/HAC) and block-bootstrap/Holm corrections are
**exploratory inference**, not immunity to model or data selection.

The original broad 20-track cohort has **126 blocked planned accounts**
because noncash corporate actions and identity histories remain unresolved.
The six-stock sensitivity is survivor-conditioned and cannot replace that
study; negative FIP findings are preserved. All synthetic experiments are
labelled as mechanical tests. Read [research status](release/research-status.md)
and [data limits](data-migration.md) before interpreting any return number.

**Source references:** Jegadeesh & Titman (1993) for momentum;
Da, Gurun & Warachka (2014) for FIP; Ledoit & Wolf (2004) as background
on covariance shrinkage (the implemented rule is fixed, not their estimator);
Sloan (1996) and Hirshleifer et al. (2004) for accrual signals;
Bailey et al. (2017) for selection/overfitting considerations.
Further references and implementation limitations appear in
[mathematics.md](mathematics.md).

## Paper strategy bridge

[Decision and planning](../trade_hub/trading/strategy.py) reuse all fourteen price definitions with the same session counts, sign conventions, ties and optimisation routines. A local account selects one Strategy and an allocation fraction (default 0.9). For either filing signal set proxy to sta or snoa, supply normalised filing vintages and use a momentum scheduling specification with holdings 5 and rebalance 21. The proxy replaces the price score. The local bridge waits for two complete closes for buy-and-hold and filings, and L+s+1 otherwise. Rebalancing starts at the first eligible decision. Halts and universe changes reset the complete history window. This deliberately differs from lifecycle per-name eligibility and capacity screens.

At decision time the planner cancels prior working targets, sizes signed shares from current equity and marks, and submits sells before buys. It never assumes an unfilled sale creates cash. An individual rejected leg can leave an asymmetric allocation. Short orders require both explicit account permission and current availability. Inspect event receipts instead of assuming target weights were attained.
