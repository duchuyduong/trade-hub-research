# Research protocol and implementation assumptions

## Research questions and fixed specifications

| Variant | Hypothesis | Formation / skip / rebalance (sessions) |
| --- | --- | --- |
| Buy and hold | Equal initial allocation; drift thereafter | none / none / once |
| Momentum | Rank cumulative returns, equal-dollar top/bottom five | 252 / 21 / 21 |
| Momentum long | Top five cumulative returns | 252 / 21 / 21 |
| Momentum short | Bottom five cumulative returns | 252 / 21 / 21 |
| FIP long | Positive cumulative return, low information discreteness | 252 / 21 / 21 |
| FIP short | Negative cumulative return, low information discreteness | 252 / 21 / 21 |
| FIP combined | Equal long/short sleeves when both exist | 252 / 21 / 21 |
| FIP + momentum | Equal-rank blend of continuity and directional return magnitude | 252 / 21 / 21 |
| Mean reversion | Rank negative five-session cumulative returns | 5 / 0 / 5 |
| Trend | Equal-weight assets with positive cumulative return | 126 / 0 / 21 |
| Low volatility | Five lowest realised daily-return volatilities | 63 / 0 / 21 |
| Minimum variance | Long-only minimum variance of shrunk sample covariance | 126 / 0 / 21 |
| Risk parity | Long-only equal risk contributions | 126 / 0 / 21 |
| Beta-neutral momentum | Project momentum targets onto dollar/beta-neutral subspace | 252 / 21 / 21 |

The FIP variants are inspired by Da, Gurun and Warachka (2014), not exact paper replications. Information discreteness is sign(cumulative return) times (fraction negative days minus fraction positive days); zero-return days are neither positive nor negative. Rank eligible assets by ascending discreteness except in the blend, which combines full-panel percentile ranks before filtering. Unlike the legacy score (cumulative return times day-count difference), this score separates the direction and continuity of information. The fixed complete-panel model has no liquidity screen or point-in-time market-cap filter; the separate lifecycle model supports explicit membership and liquidity inputs. Cross-sectional reversal is a causal daily-price alternative, not a replication of the invalid legacy overnight-to-intraday trade.

## Execution and accounting

At close t-1 a strategy receives only observations through that session. It trades at close t and earns returns on the new exposure from t to t+1. Existing positions drift between fills. The simulation uses adjusted-close total-return proxies and fractional dollar holdings, not an order book or executable intraday prices. Gross target exposure is limited to 1; realised exposure can drift above it between rebalances. Paired targets are dollar-neutral. Only the beta projection additionally imposes estimated beta neutrality. No margin, short availability, financing, liquidity capacity or corporate-action event simulation is included in this fixed-panel model. See lifecycle.md for the distinct dynamic model. The model charges one-way linear transaction costs on absolute traded notional and an annualised short borrow charge on prior-close short exposure. Cash earns zero. Equity is self-financing after trading costs: E_after = E_before - cost_rate * sum(abs(E_after * target_weights - marked_pretrade_holdings)). Insolvency raises an error. Open positions are marked at the evaluation end; liquidation fees are not applied. Sharpe uses arithmetic returns and zero risk-free rate, annualised using 252 sessions; CAGR uses the same session convention; initial transaction costs enter drawdown.

The panel validator rejects missing prices and duplicate dates or symbols rather than forward filling. This is a fixed complete-panel research baseline; it **does not eliminate survivorship bias** or solve listing/delisting and exchange-calendar coverage. Provider licences, point-in-time membership, adjustment conventions and historical availability are the user's responsibility. Do not create a complete panel by selecting only current survivors and call it an unbiased US equity study. A production-quality research dataset needs timestamped security identifiers, membership, delisting returns, split/dividend handling and dated availability checks. No legacy stats have been validated.

## Experiment design

All fourteen specifications are fixed before evaluation. The suite shares a common 274-session warm-up and divides the remaining history into an early development segment and later holdout (default 70/30). The holdout independently starts with cash and may use earlier observations as signal warm-up; it does not use development performance to select a winner. Both periods are evaluated for each of three cost assumptions. The fixed-parameter suite is a chronological holdout baseline. The optional walk-forward study is separate: 252-session training windows, 63-session disjoint evaluation windows, a predeclared three-candidate grid (base, half formation length, half rebalance interval; benchmark fixed), selection by training-only net Sharpe, cost 5 bps. Each evaluation fold starts afresh with cash and incomplete final folds are excluded; fold statistics cannot be presented as one continuous account. Once this exploratory walk-forward exercise has used the entire dataset, it is not an untouched confirmatory holdout. The manifest records data and research-source hashes, versions, symbols, periods, initial equity and parameters; the input source is explicit. Output is written to a new directory to avoid overwriting research evidence. Synthetic simulations are explicitly labelled artificial, never empirical returns. Full future-shock tests and accounting tests guard against temporal leakage and bookkeeping errors; the model remains a simplified research baseline.

## Portfolio optimisation

The sample covariance is shrunk 20% toward its diagonal and given a tiny relative ridge. Minimum variance solves the convex long-only simplex problem using projected gradient with a spectral step and explicit convergence tolerance. Equal risk contribution solves the convex logarithmic risk-budget objective using cyclic coordinate minimisation; normalised contributions must converge to equal budgets. Estimated beta-neutral momentum projects the raw momentum allocation onto the null space of the dollar and beta constraints, then normalises gross exposure. Beta is estimated against the equal-weight in-universe daily return proxy, not SPY. Projection can alter position signs and include names outside the original top/bottom rank sets. No concentration caps beyond gross target exposure are implemented. Estimated neutrality is not realised neutrality; both beta and weights can drift.

## Statistical diagnostics

For every non-benchmark fixed variant, compare aligned daily returns against the equal-weight buy-and-hold comparator. A deterministic circular paired block bootstrap (10 sessions per block, 1,000 draws, seed 42) estimates the arithmetic annualised mean excess return and its percentile 95% interval. A centered one-sided bootstrap tests positive mean excess; Holm adjustment is applied separately within each phase/cost family. These are exploratory tests, sensitive to block length and dependence, not a guarantee of inferential validity or profitability. Different cost/phase families and walk-forward candidate selection are not covered by one global correction. The minimum sample size and small fixed grids are engineering defaults, not data-driven claims.

Additional incremental FIP-versus-momentum paired comparisons are reported separately (two hypotheses per phase/cost family). The optional independent industry study adds FF3/HAC regression diagnostics. Next research gates: authenticated point-in-time stock data and actual calendar; calibration of liquidity/shortability; independently reserved confirmation; robustness across sectors/regimes and global multiple-testing controls; more extensive independent simulator comparisons. See lifecycle.md and industry-study.md.

## References

- Jegadeesh, N. and Titman, S. (1993). Returns to Buying Winners and Selling Losers. *Journal of Finance*. https://doi.org/10.1111/j.1540-6261.1993.tb04702.x
- Da, Z., Gurun, U. G. and Warachka, M. (2014). Frog in the Pan: Continuous Information and Momentum. *Review of Financial Studies*. https://doi.org/10.1093/rfs/hhu003
- Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance*. https://doi.org/10.21314/jcf.2016.322

## Independent mathematical and engineering specification

[Mathematics and literature mapping](mathematics.md) defines signal windows/filters, self-financing roots, lifecycle sizing differences, shrinkage/ERC/beta constraints, accrual proxies and inferential limits. [The audit](release/pr6-review.md) distinguishes prior evidence from independently reproduced checks. Experiment receipts are written before execution, retain failure status and exception type without sensitive messages, and become complete only after their scoped outputs succeed. Optional factor analysis has its own receipt. The original parameter grid and used industry holdout are unchanged.

For a standalone mathematical and empirical interpretation, see the
[research note](research-note.md), including why the primary historical-stock
study remains blocked by missing economic entitlements.
