"""Short-time slopes: the first step of first-order Hamiltonian learning.

At short times every measured trajectory is close to a straight line,
m(t) ~ m(0) + y t, and the slopes satisfy y = Phi c, where c holds every
individual coupling (Section 6.3 of the plan). This module fits y for each
(n, setting, state, observable) from the short-time points of a dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = ["n", "setting_id", "state", "observable"]


def fit_line(t: np.ndarray, m: np.ndarray, stderr: np.ndarray) -> tuple[float, float, float]:
    """Weighted least-squares line m = a + y t. Returns (y, y_stderr, a).

    Weights are 1/stderr^2. If any stderr is 0 (shot-free test data) the fit
    is unweighted and y_stderr is 0.
    """
    if len(t) < 2:
        raise ValueError("Need at least 2 time points to fit a slope.")
    weighted = bool(np.all(stderr > 0))
    w = 1.0 / stderr**2 if weighted else np.ones_like(t)
    A = np.column_stack([np.ones_like(t), t])
    cov = np.linalg.inv(A.T @ (w[:, None] * A))  # parameter covariance
    a, y = cov @ (A.T @ (w * m))
    return float(y), float(np.sqrt(cov[1, 1])) if weighted else 0.0, float(a)


def fit_slopes(data: pd.DataFrame, t_max: float) -> pd.DataFrame:
    """Fit the short-time slope of every trajectory using points with t <= t_max.

    Returns one row per (n, setting_id, state, observable) with columns
    ``slope, slope_stderr, intercept, n_points``. Pick ``t_max`` small enough
    that curvature is negligible; larger t_max lowers noise but biases slopes.
    """
    short = data[data["t"] <= t_max + 1e-12]
    rows = []
    for key, g in short.groupby(GROUP, sort=False):
        g = g.sort_values("t")
        y, y_err, a = fit_line(g["t"].to_numpy(), g["value"].to_numpy(), g["stderr"].to_numpy())
        rows.append((*key, y, y_err, a, len(g)))
    return pd.DataFrame(rows, columns=GROUP + ["slope", "slope_stderr", "intercept", "n_points"])
