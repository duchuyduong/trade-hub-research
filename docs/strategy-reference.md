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
Absent warm-up yields a zero target, except the initial buy-and-hold rule.

`Strategy(kind, lookback=252, skip=21, holdings=5, rebalance=21)` is the
default specification; `lookback`, `skip` and `rebalance` are **trading
sessions**. The stored `holdings` cap applies to the ranking strategies,
not to long-only optimisation over all assets. Strategies use the same
historical prices and chronological evaluation conventions.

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
sum of continuity and directional return strength. Ties are resolved in
stable identifier order, not treated as distinct economic evidence.
These are explicit adaptations of the information-continuity hypothesis in
Da, Gurun and Warachka (2014); they do not reproduce its original universe,
sorts, holding periods or implementation verbatim.

### Covariance and optimisation assumptions

The annualisation and covariance estimates are calculated from daily simple
returns. Let `S` be sample covariance with `ddof=1` and `D=diag(S)`.
The code uses `C=0.8*S+0.2*D+epsilon*I`, where the ridge `epsilon`
scales with the average diagonal variance. The 20% shrinkage intensity is
fixed, **not** statistically estimated in the sense of Ledoit-Wolf.
Minimum variance and equal risk contribution are long-only; neither
uses estimated expected returns.

Estimated beta-neutral momentum projects a raw signed vector `w` using:

```text
A = [ones(N); estimated_betas]
w_projected = w - A.T @ pinv(A @ A.T) @ (A @ w)
```

It returns cash on numerically degenerate beta inputs. It may change the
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
  scaled by current assets.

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
Full citations and distinct implementation limitations are in
[mathematics.md](mathematics.md).
