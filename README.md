# Project 5: linear regression from scratch

linreg.py has MyLinearRegression (OLS, Ridge, Lasso, no matrix inverse); run python3 test_linreg.py for the 62 checks against scikit-learn, which also writes comparison.md.
analysis.ipynb fits it to Lending Club interest rates through the Project 4 pipeline (pipeline.py, reused unchanged): test R² 0.38 vs baseline 0.
Lasso is compared at tolerance 1e-4, the stopping tolerance both solvers use; it matches to 1e-12 here because both stop on the same sweep, and report.md section 2 shows the gap on a harder design.
report.md has the write-up: agreement table, conventions, assumption audit, the log-target fix, coefficients and VIFs.
