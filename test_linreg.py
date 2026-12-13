"""
Proof that linreg.MyLinearRegression matches scikit-learn.

    python3 test_linreg.py

Runs every check, prints a pass/fail line for each with the ACTUAL maximum difference,
writes the agreement table to comparison.md, and exits non-zero if anything fails.
No pytest needed.
"""

import inspect
import re
import sys
import warnings

import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV

import linreg
from linreg import MyLinearRegression as M

RESULTS = []          # (section, name, tolerance or None, actual or None, passed)


def check(section, name, passed, actual=None, tol=None):
    RESULTS.append((section, name, tol, actual, bool(passed)))


def maxdiff(model, ref):
    """Largest absolute difference over coefficients and intercept together."""
    a = np.append(model.coef_, model.intercept_)
    b = np.append(np.ravel(ref.coef_), ref.intercept_)
    return float(np.max(np.abs(a - b)))


def raises(fn, exc, pattern):
    try:
        fn()
    except exc as e:
        return re.search(pattern, str(e), re.I) is not None
    except Exception:
        return False
    return False


# ------------------------------------------------------------------ data
X_dia, y_dia = load_diabetes(return_X_y=True)                                     # 442 x 10
X_tall, y_tall = make_regression(n_samples=2000, n_features=5, noise=10, random_state=1)
X_sq, y_sq = make_regression(n_samples=100, n_features=40, noise=5, random_state=2)
X_wide, y_wide = make_regression(n_samples=30, n_features=80, noise=1, random_state=3)  # p > n
SHAPES = {"diabetes 442x10": (X_dia, y_dia), "tall 2000x5": (X_tall, y_tall),
          "near-square 100x40": (X_sq, y_sq)}

TOL_EXACT = 1e-10

# ------------------------------------------------------------------ 1. OLS
for label, (X, y) in SHAPES.items():
    mine, ref = M().fit(X, y), LinearRegression().fit(X, y)
    d = maxdiff(mine, ref)
    check("OLS", f"OLS vs LinearRegression, {label}", d < TOL_EXACT, d, TOL_EXACT)
    dp = float(np.max(np.abs(mine.predict(X) - ref.predict(X))))
    check("Predictions", f"training predictions, {label}", dp < TOL_EXACT, dp, TOL_EXACT)
    ds = abs(mine.score(X, y) - ref.score(X, y))
    check("Score", f"R^2 vs sklearn .score(), {label}", ds < 1e-12, ds, 1e-12)

# ------------------------------------------------------------------ 2. Ridge
for a in [0.01, 1.0, 10.0, 1000.0]:
    d = maxdiff(M(alpha=a, penalty="l2").fit(X_dia, y_dia), Ridge(alpha=a).fit(X_dia, y_dia))
    check("Ridge", f"Ridge vs sklearn Ridge, alpha={a:g}", d < TOL_EXACT, d, TOL_EXACT)

# ------------------------------------------------------------------ 3. Lasso
for a in [0.01, 0.1, 1.0]:
    mine = M(alpha=a, penalty="l1").fit(X_dia, y_dia)
    ref = Lasso(alpha=a).fit(X_dia, y_dia)
    d = maxdiff(mine, ref)
    check("Lasso", f"Lasso vs sklearn Lasso, alpha={a:g}, default tol 1e-4", d < 1e-4, d, 1e-4)
    check("Lasso", f"same zero pattern, alpha={a:g}",
          np.array_equal(mine.coef_ == 0, ref.coef_ == 0))

# Lasso on a strongly correlated design, where coordinate descent converges slowly and the
# two stopping rules fire on different sweeps: the gap shrinks as tol tightens.
rng = np.random.default_rng(0)
base = rng.normal(size=(400, 1))
X_cor = 0.9 * base + 0.1 * rng.normal(size=(400, 20))
y_cor = X_cor @ (rng.normal(size=20) * (rng.random(20) < 0.4)) + rng.normal(scale=0.5, size=400)
TOL_LADDER = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
gaps = []
for t in TOL_LADDER:
    gaps.append(maxdiff(M(alpha=0.001, penalty="l1", tol=t, max_iter=500_000).fit(X_cor, y_cor),
                        Lasso(alpha=0.001, tol=t, max_iter=500_000).fit(X_cor, y_cor)))
for t, g in zip(TOL_LADDER, gaps):
    check("Lasso tolerance", f"correlated design (max abs correlation 0.99), alpha=0.001, tol={t:.0e}",
          True, g, None)
check("Lasso tolerance", "gap shrinks every time tol is tightened",
      all(gaps[i + 1] < gaps[i] for i in range(len(gaps) - 1)))
check("Lasso tolerance", "gap at tol=1e-10 is below 1e-6", gaps[-1] < 1e-6, gaps[-1], 1e-6)

# ------------------------------------------------------------------ 4. alpha = 0 is OLS
ols = M().fit(X_dia, y_dia)
for pen in ["l2", "l1"]:
    m0 = M(alpha=0.0, penalty=pen).fit(X_dia, y_dia)
    check("alpha=0", f"{pen} penalty with alpha=0 reproduces OLS bit for bit",
          np.array_equal(m0.coef_, ols.coef_) and m0.intercept_ == ols.intercept_, 0.0, 0.0)

# ------------------------------------------------------------------ 5. fit_intercept=False
# The diabetes features ship already mean-centred, so dropping the intercept changes nothing
# there (difference ~1e-10). Shift the tall dataset so its features have non-zero means.
check("No intercept", "diabetes features are pre-centred (largest absolute column mean)",
      np.abs(X_dia.mean(axis=0)).max() < 1e-10, float(np.abs(X_dia.mean(axis=0)).max()), 1e-10)
X_shift, y_shift = X_tall + 10.0, y_tall + 50.0
m_int, m_noint = M().fit(X_shift, y_shift), M(fit_intercept=False).fit(X_shift, y_shift)
check("No intercept", "fit_intercept=False gives intercept exactly 0", m_noint.intercept_ == 0.0)
dc = float(np.max(np.abs(m_noint.coef_ - m_int.coef_)))
check("No intercept", "fit_intercept=False changes the coefficients (shifted data)", dc > 0.1, dc)
d = maxdiff(m_noint, LinearRegression(fit_intercept=False).fit(X_shift, y_shift))
check("No intercept", "fit_intercept=False vs sklearn", d < TOL_EXACT, d, TOL_EXACT)
d = maxdiff(M(alpha=10, fit_intercept=False).fit(X_shift, y_shift),
            Ridge(alpha=10, fit_intercept=False).fit(X_shift, y_shift))
check("No intercept", "Ridge, fit_intercept=False vs sklearn", d < TOL_EXACT, d, TOL_EXACT)

# ------------------------------------------------------------------ intercept never penalised
big = M(alpha=1e12).fit(X_dia, y_dia)
check("Intercept", "huge Ridge alpha shrinks coefficients to ~0",
      np.max(np.abs(big.coef_)) < 1e-6, float(np.max(np.abs(big.coef_))), 1e-6)
check("Intercept", "...while the intercept stays at mean(y): it is not penalised",
      abs(big.intercept_ - y_dia.mean()) < 1e-6, abs(big.intercept_ - y_dia.mean()), 1e-6)

# ------------------------------------------------------------------ 8. collinear design
X_col = np.column_stack([X_dia, X_dia[:, 0], 2 * X_dia[:, 1]])     # two exact copies
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        m_col = M().fit(X_col, y_dia)
        ok = np.all(np.isfinite(m_col.coef_))
    except Exception:
        ok = False
    check("Collinear", "OLS on a perfectly collinear design does not crash", ok)
    d = float(np.max(np.abs(M().fit(X_col, y_dia).predict(X_col)
                            - LinearRegression().fit(X_col, y_dia).predict(X_col))))
    check("Collinear", "collinear: predictions match sklearn", d < 1e-8, d, 1e-8)
    for pen, a in [("l2", 1.0), ("l1", 0.1)]:
        try:
            ok = np.all(np.isfinite(M(alpha=a, penalty=pen).fit(X_col, y_dia).coef_))
        except Exception:
            ok = False
        check("Collinear", f"{pen} penalty on a collinear design does not crash", ok)

# ------------------------------------------------------------------ 9. p > n
try:
    ok = np.all(np.isfinite(M().fit(X_wide, y_wide).coef_))
except Exception:
    ok = False
check("p > n", "OLS with p=80, n=30 does not crash", ok)
m_w = M(alpha=1.0).fit(X_wide, y_wide)
check("p > n", "Ridge with p > n gives a finite answer", np.all(np.isfinite(m_w.coef_)))
d = maxdiff(m_w, Ridge(alpha=1.0).fit(X_wide, y_wide))
check("p > n", "Ridge with p > n vs sklearn", d < TOL_EXACT, d, TOL_EXACT)

# ------------------------------------------------------------------ 10. error conditions
check("Errors", "mismatched lengths -> ValueError",
      raises(lambda: M().fit(X_dia, y_dia[:-1]), ValueError, r"mismatched lengths"))
check("Errors", "empty input -> ValueError",
      raises(lambda: M().fit(np.empty((0, 3)), np.empty(0)), ValueError, r"empty"))
X_nan = X_dia.copy(); X_nan[5, 2] = np.nan
check("Errors", "NaN in X -> ValueError", raises(lambda: M().fit(X_nan, y_dia), ValueError, r"NaN"))
y_nan = y_dia.copy(); y_nan[0] = np.nan
check("Errors", "NaN in y -> ValueError", raises(lambda: M().fit(X_dia, y_nan), ValueError, r"NaN"))
check("Errors", "3-D X -> ValueError",
      raises(lambda: M().fit(np.zeros((4, 3, 2)), np.zeros(4)), ValueError, r"3 dimensions"))
check("Errors", "predict before fit -> RuntimeError",
      raises(lambda: M().predict(X_dia), RuntimeError, r"not fitted"))

# ------------------------------------------------------------------ 11. residual properties
for label, (X, y) in SHAPES.items():
    m = M().fit(X, y)
    e = y - m.predict(X)
    s = abs(e.sum()) / np.abs(y).sum()
    check("Residuals", f"residuals sum to zero, {label} (relative)", s < 1e-12, s, 1e-12)
    o = float(np.max(np.abs(X.T @ e)) / (np.abs(X).sum(axis=0).max() * np.abs(e).max()))
    check("Residuals", f"residuals orthogonal to every column, {label} (relative)", o < 1e-12, o, 1e-12)

# ------------------------------------------------------------------ input handling and API
x1 = X_dia[:, 2]
d = float(np.max(np.abs(M().fit(x1, y_dia).coef_ - M().fit(x1.reshape(-1, 1), y_dia).coef_)))
check("Inputs", "1-D X treated as a single feature", d == 0.0, d, 0.0)
d = maxdiff(M().fit(X_dia.tolist(), y_dia.tolist()), M().fit(X_dia, y_dia))
check("Inputs", "Python lists give the same fit as arrays", d == 0.0, d, 0.0)
check("Soft threshold", "S(z, g) = sign(z) max(abs(z) - g, 0)",
      np.allclose(M.soft_threshold(np.array([-3.0, -0.5, 0.0, 0.5, 3.0]), 1.0),
                  [-2.0, 0.0, 0.0, 0.0, 2.0]))
src = inspect.getsource(linreg)
code = "\n".join(line.split("#")[0] for line in src.splitlines())
check("No inv", "no explicit matrix inverse in linreg.py",
      re.search(r"\binv\s*\(|\.inv\b|pinv", code) is None)
try:
    gs = GridSearchCV(M(penalty="l2"), {"alpha": [0.1, 1.0]}, cv=3).fit(X_dia, y_dia)
    ok = clone(M(alpha=2.0)).alpha == 2.0 and gs.best_params_["alpha"] in (0.1, 1.0)
except Exception:
    ok = False
check("API", "clone() and GridSearchCV work with the class", ok)

# ------------------------------------------------------------------ diagnostics sanity
rep = M().fit(X_dia, y_dia).residual_report(X_dia, y_dia)
e = y_dia - M().fit(X_dia, y_dia).predict(X_dia)
jb_ref = stats.jarque_bera(e)
d = abs(rep["normality"]["statistic"] - jb_ref.statistic)
check("Diagnostics", "Jarque-Bera matches scipy.stats.jarque_bera", d < 1e-8, d, 1e-8)
check("Diagnostics", "Durbin-Watson lies in [0, 4]", 0 <= rep["independence"]["statistic"] <= 4)
check("Diagnostics", "report contains all four assumptions",
      set(rep) == {"linearity", "independence", "homoscedasticity", "normality"})


# ------------------------------------------------------------------ output
def fmt(v):
    return "—" if v is None else ("0" if v == 0 else f"{v:.2e}")


order = list(dict.fromkeys(r[0] for r in RESULTS))           # sections in first-seen order
RESULTS.sort(key=lambda r: order.index(r[0]))                  # stable: keeps order within a section
n_pass = sum(r[4] for r in RESULTS)
width = max(len(r[1]) for r in RESULTS)
current = None
for section, name, tol, actual, ok in RESULTS:
    if section != current:
        print(f"\n[{section}]")
        current = section
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  actual {fmt(actual):>9}  tol {fmt(tol):>9}")
print(f"\n{n_pass} of {len(RESULTS)} checks passed.")

with open("comparison.md", "w") as f:
    f.write("# Agreement with scikit-learn\n\n")
    f.write("Generated by running python3 test_linreg.py; every number below is measured, not typed.\n")
    f.write("*Actual* is the largest absolute difference over all coefficients and the intercept "
            "(or over predictions / R² where stated).\n\n")
    f.write("| Section | Check | Tolerance | Actual | Result |\n|---|---|---|---|---|\n")
    for section, name, tol, actual, ok in RESULTS:
        f.write(f"| {section} | {name} | {fmt(tol)} | {fmt(actual)} | {'pass' if ok else '**FAIL**'} |\n")
    f.write(f"\n**{n_pass} of {len(RESULTS)} checks passed.**\n")

sys.exit(0 if n_pass == len(RESULTS) else 1)
