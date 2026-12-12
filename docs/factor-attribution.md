# Research extension: does FIP survive richer factor controls?

**Status:** Post-hoc exploratory attribution protocol; no new empirical outcomes
are reported in this repository. The original twelve-industry study's
development and holdout periods have both already been inspected. This
extension cannot convert either into independent confirmation.

## Financial question and testable estimand

The core question is not whether an information-discreteness strategy earns
a positive return. It is whether it explains **incremental performance beyond
ordinary cross-sectional momentum**, once its shared exposures are recognised.
The two frozen contrasts are the returns of (a) FIP combined and (b)
FIP-plus-momentum minus the returns of the existing long/short momentum
strategy, matched on phase, costs and sessions.

For account return $r_{p,t}$ and daily risk-free return $r_{f,t}$, estimate

\[
r_{p,t}-r_{f,t}=\alpha_p+\boldsymbol{\beta}_p^\top f_t+\epsilon_{p,t}.
\]

For the *paired* FIP-minus-momentum return difference
$\Delta r_t=r_{\mathrm{FIP},t}-r_{\mathrm{MomStrategy},t}$, estimate

\[
\Delta r_t=\alpha_{\Delta}+\boldsymbol{\gamma}^\top f_t+u_t.
\]

**Do not subtract the risk-free rate from the paired difference:** the same
risk-free reference cancels in the subtraction. The intercept is an arithmetic
daily intercept annualised by 252; it is not a compounded CAGR.

Model specifications are fixed. Only the FF5-subset comparison is strictly nested
within FF5:

| Model | Explanatory return series |
|---|---|
| Conventional FF3 (separate source) | Mkt-RF, SMB, HML from the original three-factor daily archive |
| FF3 subset of FF5 | Mkt-RF, SMB, HML extracted from the five-factor archive |
| FF5 | Mkt-RF, SMB, HML, RMW, CMA |
| FF5 + Mom | Mkt-RF, SMB, HML, RMW, CMA, Mom |

The two three-factor specifications are intentionally **not interchangeable**:
French constructs the conventional FF3 SMB factor from size/book-to-market
sorts, while FF5 SMB averages size spreads from book-to-market, profitability
and investment sorts. Each regression uses the risk-free series from its
respective archived source. The original FF3 ZIP must hash-match the one
recorded by the completed industry experiment; silently substituting another
vintage is rejected. An observed difference between coefficients across the
two source constructions is a descriptive methodological sensitivity, not alpha.

The FF5-plus-momentum model is a particularly important diagnostic for a
strategy whose hypothesis explicitly invokes momentum. These factors do not
establish causal identification, eliminate data mining or guarantee a tradeable
risk-adjusted return. More elaborate conditioning also adds estimation risk.

## Estimation and independent validation

OLS coefficients use QR decomposition, not normal-equation inversion.
Newey-West HAC covariance uses five Bartlett-weighted lags and the finite-sample
$n/(n-k)$ multiplier, where $k$ includes the intercept. Reported
$\mathrm{se}(\hat\alpha)$ is multiplied by 252, while the $t$ statistic is
unchanged. The implementation validates full column rank, numerical finiteness,
strictly identical trading dates and at least 30 observations per regression.

The tests compare all four models, including the paired-difference estimand,
against independently fitted **statsmodels** OLS and HAC covariance. Source
parsers reject French missing-value sentinels, duplicate dates, malformed
daily rows, missing periods, incomplete ZIP structures and calendar mismatch.

Only the **pre-existing 84 industry accounts** are evaluated: 14 strategy rules
across two phases and three hypothetical fee rates. Each receives four
descriptive models. The **12 matched FIP contrasts** receive an additional
FF5-plus-momentum model. No account, candidate or period is dropped or
reweighted based on the new output. This produces 348 rows, where the
reported difference rows are distinctly labelled.

## Reproduce with independently obtained source archives

Obtain the original daily ZIP archives from the [Kenneth R. French Data
Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):

- 12 Industry Portfolios [Daily], used for the existing study.
- Fama/French 3 Factors [Daily], used in the existing study and required here.
- Fama/French 5 Factors (2x3) [Daily], used here.
- Momentum Factor (Mom) [Daily], used here.

Retain each downloaded ZIP in a private, ignored directory; do not add its
contents, market-data responses or generated daily returns to Git. The library
may revise historical returns, so provenance hashes are essential.

From an installed checkout, first reproduce the original study, or use an
already-completed original study with the *same frozen protocol*:

    python -m trade_hub.research.industry_study \
      --archive /private/12_Industry_Portfolios_daily_CSV.zip \
      --factor-archive /private/F-F_Research_Data_Factors_daily_CSV.zip \
      --output results/industry-original

    python -m trade_hub.research.extended_factors \
      --study results/industry-original \
      --three-archive /private/F-F_Research_Data_Factors_daily_CSV.zip \
      --five-archive /private/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip \
      --momentum-archive /private/F-F_Momentum_Factor_daily_CSV.zip \
      --output results/industry-attribution

Each output directory must be new. The extension reads the completed
experiment's original summary.csv, every daily.csv and all three original factor
archives. It requires the full 14 x 3 x 2 account grid, checks all required
sessions and writes:

- **factor_attribution.csv** — estimated alphas, HAC uncertainty, betas and
  regression context, including all paired return-difference rows.
- **manifest.json** — original study manifest digest, both factor ZIP SHA-256
  digests, the original FF3 archive identity, every original daily-file digest,
  package source identity and
  explicit complete/failed status.

The extension **does not rerun strategy selection**, access an external broker,
download data in default tests or change the original account performance.

## Interpretation and limits

The outcome must be reported regardless of sign. For an incremental FIP claim,
examine the paired spread, not merely the FIP standalone intercept. Compare
the intercept across nested models and contrast the estimate with its HAC
uncertainty. A robust-looking result across models is still only exploratory:
the industry portfolios are twelve revised research indices rather than
investable shares; execution, short availability, memberships and security
corporate actions are not reconstructed from these inputs.

The original stock-level cohort remains blocked by unresolved issuer and
noncash-distribution evidence. The separately documented six-stock sensitivity
was survivor-conditioned and did not establish a positive incremental effect.
This extension is **post hoc** on an already-used sample, adds multiple
diagnostics and must not be described as a fresh preregistered test.

Stronger confirmation would require (i) a genuinely reserved out-of-sample
source with authenticated point-in-time security histories, (ii) a
precommitted design and multiplicity family, (iii) cost and borrow evidence,
and (iv) a clear account of sample selection and provider revisions.

## Methodological references

- Da, Gurun and Warachka (2014), information discreteness and momentum:
  https://doi.org/10.1093/rfs/hhu003
- Fama and French (2015), five-factor asset pricing:
  https://doi.org/10.1016/j.jfineco.2014.10.010
- Kenneth R. French Data Library, daily momentum and FF5 series:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Newey and West (1987), HAC covariance:
  https://doi.org/10.2307/1913610
