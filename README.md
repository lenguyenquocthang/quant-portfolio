# Quantitative Finance & Econometrics Portfolio

**Le Nguyen Quoc Thang**, MSc student in Mathematical Economics. Research interests: algorithmic trading, volatility forecasting, and data science for financial time series.

**[Project catalogue](https://lenguyenquocthang.github.io/quant-portfolio/)**: nine studies with a key figure each, links to every overview page, scroll presentation and report, and a table of methods by project (Vietnamese/English).

## Research projects

Each project has its own repository with data, Python code, a research report and a scroll presentation (Vietnamese/English).

| Project | Methods | Main findings |
|---|---|---|
| **US trade, inflation and growth, 1970–2021**<br>[Repository](https://github.com/lenguyenquocthang/us-trade-inflation-growth-var) · [Site](https://lenguyenquocthang.github.io/us-trade-inflation-growth-var/) | VAR, Granger tests with HC3 errors, bootstrap impulse responses, Cholesky and generalised FEVD, Johansen, Diebold–Mariano | An export shock goes with GDP growth 0.88 pp higher in the same year and 0.58 pp lower a year later; the growth–inflation link is confined to 1972–1982; the VAR does not beat the historical mean out of sample |
| **Tail risk of Vietnamese bank stocks, 2020–2023** (group study)<br>[Repository](https://github.com/lenguyenquocthang/var-es-vietnam-bank-stocks) · [Site](https://lenguyenquocthang.github.io/var-es-vietnam-bank-stocks/) | VaR and ES by normal, Student-t, historical and filtered historical simulation, GARCH-t, bootstrap intervals, Kupiec, Christoffersen, Diebold–Mariano | One-week 99% portfolio VaR ranges from 9.3% to 13.8% by method; 2 of 30 coverage tests are rejected; losses on violations usually exceed the ES forecast |
| **Frontier markets and the S&P 500, 2014–2024** (group study)<br>[Repository](https://github.com/lenguyenquocthang/copula-frontier-markets-us) · [Site](https://lenguyenquocthang.github.io/copula-frontier-markets-us/) | AR–GJR-GARCH filters, 17 copula families, bootstrap intervals, goodness-of-fit, symmetry and stability tests, out-of-sample log scores | Argentina depends moderately on the S&P 500 (Kendall's τ 0.25), Vietnam, Croatia, Morocco and Oman weakly; joint sharp falls are 1.7–5 times as frequent as under independence; tail asymmetry and a COVID-19 break are not established |
| **Asset pricing and market risk of HOSE stocks, 2023–2024**<br>[Repository](https://github.com/lenguyenquocthang/asset-pricing-toolkit-hose) · [Site](https://lenguyenquocthang.github.io/asset-pricing-toolkit-hose/) | Factor, bond and option pricing library, VaR and ES by historical simulation, normal and GARCH-t, block bootstrap, Kupiec, Christoffersen, moment-matched binomial tree, rolling forecasts | The 99% VaR is rejected in 10 of 12 backtests, while the 95% historical VaR passes the Kupiec test; 90% intervals from the tree cover 88–94% of prices, but the tree does not beat a random walk |
| **EUR/USD forecasts with ARIMA and GARCH, 2018–2024** (group study)<br>[Repository](https://github.com/lenguyenquocthang/eurusd-arima-garch) · [Site](https://lenguyenquocthang.github.io/eurusd-arima-garch/) | ADF, KPSS, subset ARIMA, joint ARMA–GARCH by maximum likelihood, GJR-GARCH-t, Diebold–Mariano, Clark–West, QLIKE, model confidence set, VaR coverage tests | ARIMA does not beat the random walk over 104 out-of-sample weeks (RMSE ratio 1.026); GARCH fits well in sample but does not beat a constant variance out of sample; 95% VaR passes the coverage tests |
| **Net interest margin of Vietnamese banks, 2013–2023**<br>[Repository](https://github.com/lenguyenquocthang/nim-determinants-vietnam-banks) · [Site](https://lenguyenquocthang.github.io/nim-determinants-vietnam-banks/) | Pooled OLS, FEM, REM, FGLS, Mundlak, wild cluster bootstrap, Nickell bias, rolling-origin forecasts | Higher capital and loan-to-deposit ratios go with a higher NIM, bad loans with a lower one; macro effects are weakly identified with 11 years; last year's NIM is the better forecast |
| **Net interest margin of Vietnamese banks, 2018–2023**<br>[Repository](https://github.com/lenguyenquocthang/nim-determinants-vietnam-banks-2018-2023) · [Site](https://lenguyenquocthang.github.io/nim-determinants-vietnam-banks-2018-2023/) | FEM with bank-clustered errors, within/between decomposition, wild bootstrap by year, PGBank case study | A 1-pp higher bad-loan ratio goes with a 0.055-pp lower NIM; the equity effect is between banks, not within them |
| **Systematic risk of Vietnamese bank stocks, 2020–2024**<br>[Repository](https://github.com/lenguyenquocthang/single-index-model-vn-banks) · [Site](https://lenguyenquocthang.github.io/single-index-model-vn-banks/) | Single-index model, HAC errors, Dimson and Blume betas, Breusch–Pagan LM, two-index model, EGP portfolio, block bootstrap | Eight of 12 betas exceed 1; a banking-sector factor remains after the market; the EGP portfolio does not beat equal weight out of sample |
| **Sleep disorder and lifestyle factors** (group study)<br>[Repository](https://github.com/lenguyenquocthang/sleep-disorder-logit) · [Site](https://lenguyenquocthang.github.io/sleep-disorder-logit/) | LPM, logit, probit, Firth logit, multinomial logit, profile-clustered errors, cross-validation grouped by profile | BMI is the strongest factor (Cramér's V 0.81); on unseen profiles BMI alone classifies 90.6% correctly, against 74.2% for a three-factor model; splitting by row overstates performance (synthetic data, no medical conclusion) |

## Other work

| Project | Methods | Content |
|---|---|---|
| [frontier-markets-copula-research](https://github.com/lenguyenquocthang/frontier-markets-copula-research) | GJR-GARCH-copula, ARMA-APARCH, DCC, spillover index, wavelet coherence | Summaries of three team research reports |

## Approach

- Check data, units and variable coding before modelling.
- Match inference to the number of independent clusters or years.
- Test models against a simple benchmark out of sample.
- Report effect sizes and intervals alongside p-values.

Academic analysis, not investment advice.
