# Project 5 report: linear regression from scratch

## 1. Dataset, and why a linear model

Lending Club loans from OpenIntro: 10,000 funded loans issued January to March 2018. The target is the interest rate in percentage points (pp). The Project 4 pipeline is reused unchanged and turns 38 raw columns into 101 features. 8,000 rows for training, 2,000 locked away for one final test.

Why linear: a loan rate is set from a list of credit signals (term, card balances, credit limit, delinquencies), and a sum of weighted signals is a natural first model for that. A linear model also gives coefficients that can be read in pp, which was the point of this project.

| Model | Train R² | CV R² | Test R² | Test RMSE (pp) |
|---|---|---|---|---|
| Baseline (predict the training mean) | 0.000 | -0.001 | 0.000 | 5.15 |
| Ridge, alpha 100 | 0.372 | 0.359 | 0.379 | 4.06 |
| Lasso, alpha 0.003 | 0.373 | 0.359 | 0.381 | 4.05 |
| Ridge on log(rate) with smearing | 0.359 | 0.344 | 0.370 | 4.09 |

Alpha was picked by 5-fold cross-validation on the training rows only. The test set was scored once, at the end.

## 2. Agreement with scikit-learn

Largest absolute difference across coefficients and intercept (full table with all 62 checks in comparison.md).

| Comparison | Tolerance | Largest difference |
|---|---|---|
| OLS vs LinearRegression (3 data shapes) | 1e-10 | 8.5e-13 |
| Predictions (3 shapes) | 1e-10 | 1.3e-12 |
| R² vs sklearn score | 1e-12 | 1.1e-16 |
| Ridge, alpha 0.01 to 1000 | 1e-10 | 1.7e-12 |
| Lasso, alpha 0.01 to 1, stopping tolerance 1e-4 | 1e-4 | 1.0e-12 |
| No intercept, OLS and Ridge | 1e-10 | 7.9e-13 |
| Ridge with more features than rows (80 vs 30) | 1e-10 | 8.9e-13 |
| Collinear columns, predictions | 1e-8 | 1.7e-13 |
| alpha 0 vs plain OLS | exact | 0 |

Why Lasso matches far better than 1e-4 on the diabetes data: my coordinate descent does the same cyclic updates as scikit-learn and both stopped on the same sweep, so they land on the same numbers. That is luck of the data, not a guarantee. On a hard design (two features correlated at 0.99, alpha 0.001) the two stop on different sweeps and the gap is 3.4e-2 at tolerance 1e-4. Tightening the tolerance shrinks it every time: 3.7e-4 at 1e-6, 4.7e-6 at 1e-8, 4.3e-8 at 1e-10. So the stopping tolerance controls how close both get to the true answer; it does not cap the gap between them at 1e-4.

## 3. Conventions

Intercept: features and target are centred, the penalised problem is solved without an intercept, and the intercept is mean(y) minus mean(X) times the weights, so it is never penalised.

Alpha scaling: Ridge minimises squared error plus alpha times the sum of squared weights (no 1/n); Lasso minimises squared error divided by 2n plus alpha times the sum of absolute weights, exactly as scikit-learn does, so Ridge's 100 and Lasso's 0.003 are not on the same scale.

## 4. Assumption audit

On the tuned Ridge, training rows. With 8,000 rows every test rejects tiny departures, so each verdict also looks at size.

| Assumption | Number | Picture | Verdict |
|---|---|---|---|
| Linearity | RESET F = 4.3, p = 0.01; mean residual per decile within 0.32 pp of zero | residuals vs fitted | Holds roughly; highest-rate loans under-predicted by about 0.3 pp |
| Independence | Durbin-Watson 1.98; month means differ by under 0.06 pp; no clustering by state (p = 1.0) | rolling mean in row order | Holds, but only three months of data |
| Equal variance | Breusch-Pagan 216, p < 0.001; residual SD 2.7 pp at low rates, 4.9 pp at high | scale-location | Violated: spread grows 1.8 times |
| Normality | Jarque-Bera 1,764; skew 0.95; excess kurtosis 1.3 | Q-Q plot | Violated: long right tail |

Cost: point predictions are fine, but any interval that assumes equal, normal errors is too wide for safe borrowers and too narrow for risky ones.

## 5. What changed in 3c

Growing spread plus a right tail suggests errors proportional to the rate, so I modelled log(rate). Predictions are turned back with exp and multiplied by a smearing factor (1.05), learned inside fit so cross-validation re-learns it per fold. Without it the model under-predicts by 0.55 pp on average.

| | Before | After |
|---|---|---|
| CV R² (original scale) | 0.359 | 0.344 |
| Test R² | 0.379 | 0.370 |
| Breusch-Pagan | 216 | 11 |
| Residual SD ratio, top vs bottom decile | 1.81 | 0.99 |
| Jarque-Bera / skew | 1,764 / 0.95 | 76 / 0.24 |
| RESET F (linearity) | 4.3 | 30.7 |

The fix worked on what it targeted: equal spread and near-normal errors. It made linearity worse and accuracy slightly worse. I keep the plain Ridge for predicting rates and would use the log model for prediction intervals.

## 6. Coefficients

Units come from the pipeline's scalers. Partial associations among funded loans, not causes.

| Feature | Ridge coefficient | Unit | VIF |
|---|---|---|---|
| Loan term | +1.77 | pp per SD (term is 36 or 60 months) | 1.2 |
| Cards carrying a balance | +1.23 | pp per SD | 5.8 |
| Total credit limit | -1.08 | pp per SD of log(1 + limit) | 3.6 |
| No delinquency on record | -1.00 | pp, yes vs no | 2.5 |
| Accounts never delinquent | -0.44 | pp from 0% to 100% | 2.2 |

71 of 101 columns have VIF above 10, and I decline to interpret them. 65 are infinite: every one-hot block keeps all levels next to an intercept, so the dummies are exact copies of each other. Only differences between levels of one category mean anything. Three public-record counts (VIF 38 to 146) and open credit lines vs open card accounts (about 19 and 20) also overlap too much to split.

Ridge vs Lasso: same CV R² (0.359). Lasso sets 31 coefficients to exactly zero, 27 of them dummies (mostly small states), while Ridge keeps all 101, shrunk. Same fit, Lasso's is the shorter description.

What the model cannot tell: the rate a declined applicant would get. Every row is a loan that was approved.

## 7. Was linear the right choice?

Yes, as an honest, readable baseline; no, if the goal were pricing loans accurately.

For: the CV curve is flat from alpha 0.01 to 100, so the model is not overfitting, and train, CV and test agree within 0.02. The coefficients have sensible signs and readable units.

Against: it explains only about 37% of the variance and leaves a typical error of 4 pp. The rest is mostly missing information (grade, which sets the rate, was excluded as leakage in Project 4) plus curvature that the RESET test catches and the log fix exposed. A tree model may capture that curvature; I did not test one here, so I cannot say by how much.
