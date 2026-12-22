"""Coefficient-wise learning: solve y = Phi c for every individual coupling.

This is the baseline that assumes no law. Each pair gets its own J_i_j and
each site its own h_k, and all of them are fitted from the short-time slopes
by weighted least squares. ``fit_power_law`` then fits J0 and alpha to those
couplings, so the baseline ends with the same numbers the law method learns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .features import design_matrix


def fit_couplings(slopes: pd.DataFrame, n: int, setting_id: int = 0) -> pd.DataFrame:
    """Fit every coupling of size ``n`` from the output of ``fit_slopes``.

    Returns one row per unknown with columns ``name, value, stderr``. Slopes
    are weighted by 1/slope_stderr^2. If any slope_stderr is 0 (shot-free
    test data) the fit is unweighted and stderr is 0.

    Raises ValueError if the data cannot pin down every unknown, which
    happens when there are too few distinct states.
    """
    rows = slopes[(slopes["n"] == n) & (slopes["setting_id"] == setting_id)]
    if rows.empty:
        raise ValueError(f"No slopes for n={n}, setting_id={setting_id}.")
    phi, names = design_matrix(rows, n)

    rank = np.linalg.matrix_rank(phi)
    if rank < len(names):
        raise ValueError(
            f"Not enough data: {len(names)} unknowns but Phi has rank {rank}. Add more states."
        )

    y = rows["slope"].to_numpy()
    sigma = rows["slope_stderr"].to_numpy()
    weighted = bool(np.all(sigma > 0))
    w = 1.0 / sigma if weighted else np.ones_like(y)

    # Scale each row by 1/sigma, then ordinary least squares.
    c, *_ = np.linalg.lstsq(w[:, None] * phi, w * y, rcond=None)
    if weighted:
        cov = np.linalg.inv((w[:, None] * phi).T @ (w[:, None] * phi))
        err = np.sqrt(np.diag(cov))
    else:
        err = np.zeros(len(names))
    return pd.DataFrame({"name": names, "value": c, "stderr": err})


def _power_law(d, J0, alpha):
    return J0 * d ** (-alpha)


def fit_power_law(couplings: pd.DataFrame) -> dict:
    """Fit J_ij = J0 |i-j|^(-alpha) to the output of ``fit_couplings``.

    Fits the power law directly (not log J vs log d), so couplings that noise
    pushes to zero or below are fine. Returns a dict with ``J0, J0_stderr,
    alpha, alpha_stderr, h, h_stderr, chi2_red``.

    With error bars, ``chi2_red`` near 1 means the couplings follow the law
    within noise. Much larger than 1 means they scatter around it more than
    the noise explains (e.g. epsilon > 0), and the error bars are too small.
    Without error bars (all stderr 0), the fit is unweighted and the error
    bars come from the scatter around the law instead; ``chi2_red`` is NaN.
    """
    is_J = couplings["name"].str.startswith("J_")
    J, h = couplings[is_J], couplings[~is_J]
    d = np.array([int(b) - int(a) for _, a, b in J["name"].str.split("_")], dtype=float)
    if len(np.unique(d)) < 2:
        raise ValueError("Need couplings at 2 or more distances (n >= 3) to fit alpha.")

    y, sigma = J["value"].to_numpy(), J["stderr"].to_numpy()
    weighted = bool(np.all(sigma > 0))
    p0 = (y[d == 1].mean(), 1.0)
    if weighted:
        (J0, alpha), cov = curve_fit(_power_law, d, y, p0=p0, sigma=sigma, absolute_sigma=True)
        resid = (y - _power_law(d, J0, alpha)) / sigma
        chi2_red = float(resid @ resid / (len(y) - 2)) if len(y) > 2 else float("nan")
    else:
        (J0, alpha), cov = curve_fit(_power_law, d, y, p0=p0)
        chi2_red = float("nan")

    hv, hs = h["value"].to_numpy(), h["stderr"].to_numpy()
    if np.all(hs > 0):  # inverse-variance weighted mean
        w = 1.0 / hs**2
        h_mean, h_err = float(w @ hv / w.sum()), float(1.0 / np.sqrt(w.sum()))
    else:
        h_mean = float(hv.mean())
        h_err = float(hv.std(ddof=1) / np.sqrt(len(hv))) if len(hv) > 1 else 0.0

    return {
        "J0": float(J0), "J0_stderr": float(np.sqrt(cov[0, 0])),
        "alpha": float(alpha), "alpha_stderr": float(np.sqrt(cov[1, 1])),
        "h": h_mean, "h_stderr": h_err, "chi2_red": chi2_red,
    }
