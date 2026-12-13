"""
Linear regression from scratch: OLS, Ridge (closed form) and Lasso (coordinate descent).

    from linreg import MyLinearRegression

    MyLinearRegression().fit(X, y)                          # ordinary least squares
    MyLinearRegression(alpha=1.0, penalty="l2").fit(X, y)   # Ridge
    MyLinearRegression(alpha=0.1, penalty="l1").fit(X, y)   # Lasso

Objectives, chosen to match scikit-learn exactly so alphas carry over one-to-one:

    OLS    : ||y - Xw - b||^2
    Ridge  : ||y - Xw - b||^2 + alpha * ||w||^2                (no 1/n)
    Lasso  : (1 / 2n) * ||y - Xw - b||^2 + alpha * ||w||_1     (with 1/2n)

The intercept b is never penalised: with fit_intercept=True the features and target are
centred, the penalised problem is solved without an intercept, and b is recovered as
mean(y) - mean(X) @ w.

No matrix is ever explicitly inverted. OLS uses lstsq (minimum-norm, so collinear and
p > n designs do not crash); Ridge uses solve on the regularised normal equations.
"""

import warnings

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin


class MyLinearRegression(RegressorMixin, BaseEstimator):
    """OLS, Ridge or Lasso. Inherits from sklearn's BaseEstimator only so that it can be
    cloned and tuned inside a Pipeline or GridSearchCV; every computation is in this file."""

    def __init__(self, alpha=0.0, penalty="l2", fit_intercept=True, tol=1e-4, max_iter=10_000):
        self.alpha = alpha
        self.penalty = penalty
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.max_iter = max_iter

    # ------------------------------------------------------------------ input checks
    @staticmethod
    def _as_2d(X):
        """Return X as a 2-D float array. Accepts lists, 1-D arrays (one feature) and
        sparse matrices; rejects 3-D input, empty input and NaN."""
        if hasattr(X, "toarray"):           # scipy sparse, e.g. from a OneHotEncoder
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"X must be 1-D or 2-D; got an array with {X.ndim} dimensions "
                             f"and shape {X.shape}.")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(f"X is empty (shape {X.shape}); need at least one row and one column.")
        if np.isnan(X).any():
            raise ValueError(f"X contains {int(np.isnan(X).sum())} NaN value(s); impute or "
                             f"drop them before fitting.")
        return X

    @staticmethod
    def _as_1d(y):
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D; got shape {y.shape}.")
        if y.shape[0] == 0:
            raise ValueError("y is empty; need at least one target value.")
        if np.isnan(y).any():
            raise ValueError(f"y contains {int(np.isnan(y).sum())} NaN value(s).")
        return y

    def _check_xy(self, X, y):
        X, y = self._as_2d(X), self._as_1d(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y have mismatched lengths: X has {X.shape[0]} rows, "
                             f"y has {y.shape[0]} values.")
        return X, y

    # ------------------------------------------------------------------ fitting
    def fit(self, X, y):
        X, y = self._check_xy(X, y)
        if self.penalty not in ("l1", "l2"):
            raise ValueError(f"penalty must be 'l1' or 'l2'; got {self.penalty!r}.")
        if self.alpha < 0:
            raise ValueError(f"alpha must be non-negative; got {self.alpha}.")

        if self.fit_intercept:
            x_mean, y_mean = X.mean(axis=0), y.mean()
            Xc, yc = X - x_mean, y - y_mean          # centring: the intercept leaves the problem
        else:
            x_mean, y_mean = np.zeros(X.shape[1]), 0.0
            Xc, yc = X, y

        if self.alpha == 0:
            w = self._ols(Xc, yc)
        elif self.penalty == "l2":
            w = self._ridge(Xc, yc, self.alpha)
        else:
            w = self._lasso(Xc, yc, self.alpha)

        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w) if self.fit_intercept else 0.0
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def _ols(X, y):
        """Minimum-norm least squares. Handles collinear and p > n designs."""
        w, *_ = np.linalg.lstsq(X, y, rcond=None)
        return w

    @staticmethod
    def _ridge(X, y, alpha):
        """Closed form: solve (X'X + alpha I) w = X'y. The intercept is not in X here,
        so it is not penalised. X'X + alpha I is positive definite for alpha > 0, so this
        is well posed even when p > n or columns are collinear."""
        p = X.shape[1]
        return np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ y)

    @staticmethod
    def soft_threshold(z, gamma):
        """S(z, gamma) = sign(z) * max(|z| - gamma, 0)."""
        return np.sign(z) * np.maximum(np.abs(z) - gamma, 0.0)

    def _lasso(self, X, y, alpha):
        """Cyclic coordinate descent on (1/2n)||y - Xw||^2 + alpha ||w||_1.

        For coordinate j, holding the others fixed, the objective is a 1-D quadratic plus
        alpha|w_j|. Setting its subgradient to zero gives
            w_j = S(rho_j, n * alpha) / ||x_j||^2,   rho_j = x_j' (r + x_j w_j),
        where r is the current residual. Stops when the largest coefficient change in a
        full sweep falls below tol * max(1, max|w|)."""
        n, p = X.shape
        w = np.zeros(p)
        r = y.copy()                                  # residual y - Xw with w = 0
        col_sq = (X ** 2).sum(axis=0)
        for it in range(self.max_iter):
            max_change = 0.0
            for j in range(p):
                if col_sq[j] == 0:
                    continue
                w_old = w[j]
                rho = X[:, j] @ r + col_sq[j] * w_old
                w[j] = self.soft_threshold(rho, n * alpha) / col_sq[j]
                if w[j] != w_old:
                    r -= X[:, j] * (w[j] - w_old)
                    max_change = max(max_change, abs(w[j] - w_old))
            if max_change < self.tol * max(1.0, np.abs(w).max()):
                self.n_iter_ = it + 1
                return w
        self.n_iter_ = self.max_iter
        warnings.warn(f"Lasso did not converge in {self.max_iter} sweeps; increase max_iter "
                      f"or loosen tol (currently {self.tol}).", RuntimeWarning)
        return w

    # ------------------------------------------------------------------ prediction
    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("This MyLinearRegression is not fitted yet; call fit first.")
        X = self._as_2d(X)
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(f"X has {X.shape[1]} features; the model was fitted on "
                             f"{self.coef_.shape[0]}.")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 = 1 - SS_res / SS_tot."""
        X, y = self._check_xy(X, y)
        resid = y - self.predict(X)
        ss_res = resid @ resid
        ss_tot = ((y - y.mean()) ** 2).sum()
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1.0 - ss_res / ss_tot)

    # ------------------------------------------------------------------ diagnostics
    def residual_report(self, X, y):
        """The four classical assumption diagnostics, computed from the residuals.

        linearity          RESET-style F test: do fitted^2 and fitted^3 explain the residuals?
        independence       Durbin-Watson on the residuals in row order (meaningful only if
                           row order is meaningful, e.g. time)
        homoscedasticity   Breusch-Pagan (Koenker form) on the fitted values: n * R^2 of
                           squared residuals regressed on fitted
        normality          Jarque-Bera, with skew and excess kurtosis
        """
        X, y = self._check_xy(X, y)
        fitted = self.predict(X)
        e = y - fitted
        n = len(e)

        # linearity: regress residuals on [1, f^2, f^3] (f standardised for conditioning)
        f = (fitted - fitted.mean()) / (fitted.std() or 1.0)
        Z = np.column_stack([np.ones(n), f ** 2, f ** 3])
        g, *_ = np.linalg.lstsq(Z, e, rcond=None)
        ss_res_aux = ((e - Z @ g) ** 2).sum()
        ss_res_base = ((e - e.mean()) ** 2).sum()
        df1, df2 = 2, n - 3
        F = ((ss_res_base - ss_res_aux) / df1) / (ss_res_aux / df2) if ss_res_aux > 0 else 0.0
        reset_p = float(stats.f.sf(F, df1, df2))

        # independence
        dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))

        # homoscedasticity: Koenker-Breusch-Pagan on fitted values
        e2 = e ** 2
        W = np.column_stack([np.ones(n), fitted])
        h, *_ = np.linalg.lstsq(W, e2, rcond=None)
        r2_aux = 1 - ((e2 - W @ h) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
        bp = float(n * r2_aux)
        bp_p = float(stats.chi2.sf(bp, 1))

        # normality
        skew = float(stats.skew(e))
        exkurt = float(stats.kurtosis(e))             # excess kurtosis (normal = 0)
        jb = float(n / 6 * (skew ** 2 + exkurt ** 2 / 4))
        jb_p = float(stats.chi2.sf(jb, 2))

        return {
            "linearity": {"test": "RESET F (fitted^2, fitted^3)", "statistic": float(F),
                          "p_value": reset_p},
            "independence": {"test": "Durbin-Watson (row order)", "statistic": dw,
                             "note": "about 2 means no first-order autocorrelation"},
            "homoscedasticity": {"test": "Breusch-Pagan (Koenker), fitted values",
                                 "statistic": bp, "p_value": bp_p},
            "normality": {"test": "Jarque-Bera", "statistic": jb, "p_value": jb_p,
                          "skew": skew, "excess_kurtosis": exkurt},
        }
