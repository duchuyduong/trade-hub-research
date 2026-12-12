# Independent historical industry research experiment

## Predeclared exploratory protocol

Primary question: does information continuity add useful performance relative to the ordinary cross-sectional momentum baseline after estimated trading costs? The fixed hypotheses compare FIP combined and FIP+momentum with momentum at each cost and chronological segment, using the same aligned portfolio returns and Holm-adjusted paired block bootstrap. The 14 price/benchmark variants are evaluated without dropping unfavorable results. Compare them also to the equal-weight buy-and-hold comparator. The optional factor model regresses account excess returns on daily Fama/French Mkt-RF, SMB and HML and reports arithmetic annualised intercept, Newey–West HAC standard error (five lags), t-statistic, exposures and R-squared. The model is descriptive; it is not the definition of an executable alpha strategy. No selection of winner after evaluating the holdout.

The source is the **Kenneth R. French Data Library, 12 Industry Portfolios [Daily], value-weighted return section**, dated 2000-01-01 to 2024-12-31 inclusive, with the optional Fama/French daily three-factor archive. The assets are research portfolios, not individual listed stocks or instruments. This is a secondary independent industry-level experiment, not a recreation of the original MySQL stock universe. The fixed dates precede the implementation result; they are not chosen using the experiment's output. The original archive can be revised, so this is not a point-in-time data vintage. The daily return percentages are converted to decimals and compounded into index levels; no sentinel or missing values are filled. Require matching session calendars for factor regressions. Data are downloaded at run time or provided as the exact original ZIP file, with SHA-256 provenance. Data owner copyright: Eugene F. Fama and Kenneth R. French. Raw inputs and derived daily series are not committed or redistributed as a dataset; aggregate research diagnostics are recorded for review. Verify data rights before public sharing.

```sh
python -m trade_hub.research.industry_study --factors --output results/industry
# Offline replay with the same independently retained original source archives:
python -m trade_hub.research.industry_study --archive /private/12_Industry_Portfolios_daily_CSV.zip \
  --factor-archive /private/F-F_Research_Data_Factors_daily_CSV.zip --output results/industry-replay
```

The fixed-panel return strategy assumes close-to-next-close trading of a hypothetical adjusted total-return series. Industry portfolios are not directly tradable at those values; costs and borrowing scenarios are illustrative. The fixed cohort of industry groups is not equivalent to a point-in-time stock universe. Do not claim original stock-level alpha, executable performance, or exact academic replication from this study. The study is exploratory, including its chronological holdout, and a separately reserved, independently acquired confirmation dataset is needed for stronger claims. See `research.md` for existing price model details and `lifecycle.md` for the individual-security event-aware simulation.

Sources: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html and https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_12_ind_port.html. FIP: Da, Gurun and Warachka (2014), https://doi.org/10.1093/rfs/hhu003. Net operating assets: Hirshleifer, Hou, Teoh and Zhang (2004), https://doi.org/10.1016/j.jacceco.2004.10.002. Methodological choices and proxies are described explicitly; no exact replication claimed.

The 2026-12-10 study is summarised without numerical outputs in [the empirical research record](release/research-status.md).

## Exploratory dependence diagnostics

After the frozen study, run `python -m trade_hub.research.robustness --study results/industry --factor-archive /private/F-F_Research_Data_Factors_daily_CSV.zip --output results/industry-robustness`. It verifies the factor archive identity, hashes every daily account input, reports all 48 FIP contrasts at blocks 5/10/21/63 (2,000 draws, seed 42), Holm correction across all phase/cost contrasts per block and across all sensitivity contrasts, plus 252 FF3 regressions at HAC lags 0/5/21. It also reports RF-excess Sharpe and arithmetic market-return differences. It makes no selection, changes no account and creates no new confirmation sample. Additional generated diagnostics stay outside Git.

## Post-hoc momentum-adjusted factor sensitivity

An optional [traditional FF3, FF5-subset, FF5 and FF5-plus-momentum attribution extension](factor-attribution.md)
examines all existing accounts and both predeclared FIP-minus-momentum
contrasts. It checks exact session alignment and archive identities; its
statistical tests are verified against statsmodels. Both original phases
have been used, so this is explicitly exploratory analysis, **not an
independently confirmed result**. No new empirical outcome is claimed here.
