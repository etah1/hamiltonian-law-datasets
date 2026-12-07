"""Coefficient-wise learning: solve y = Phi c for every individual coupling.

This is the baseline that assumes no law. Each pair gets its own J_i_j and
each site its own h_k, and all of them are fitted from the short-time slopes
by weighted least squares.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
