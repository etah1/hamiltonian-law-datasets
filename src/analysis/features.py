"""Design matrix Phi for coefficient-wise learning: slopes y = Phi c.

At t = 0 every measured slope is linear in the unknown couplings:

    d<O>/dt |_{t=0} = i <[H, O]> = sum_k c_k * i <[P_k, O]>

where H = sum_k c_k P_k. One row of Phi is the numbers i <[P_k, O]> for one
(state, observable) pair. They depend only on the starting product state,
not on any data, so Phi is built from pure math.

The coefficient-wise method assumes no law: every pair i < j gets its own
ZZ coupling ``J_i_j`` and every site its own X field ``h_k``. That is
n(n-1)/2 + n unknowns, compared with 3 (J0, alpha, h) for the law.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp, Statevector

from src.dataset.dynamics import select_observables
from src.solvers import expectation


def coupling_terms(n: int) -> dict[str, SparsePauliOp]:
    """One Pauli term per unknown: ``J_i_j`` -> Z_i Z_j for every pair,
    ``h_k`` -> X_k for every site. The order here is the column order of Phi."""
    if n < 2:
        raise ValueError("Need at least 2 qubits.")
    terms = {}
    for i in range(n):
        for j in range(i + 1, n):
            terms[f"J_{i}_{j}"] = SparsePauliOp.from_sparse_list([("ZZ", [i, j], 1.0)], num_qubits=n)
    for k in range(n):
        terms[f"h_{k}"] = SparsePauliOp.from_sparse_list([("X", [k], 1.0)], num_qubits=n)
    return terms


def feature_row(state_code: str, op: SparsePauliOp, terms: dict[str, SparsePauliOp]) -> np.ndarray:
    """i <[P_k, O]> in the product state ``state_code``, for every term P_k."""
    # Qiskit labels put qubit 0 on the right, our codes on the left: reverse.
    psi = Statevector.from_label(state_code[::-1])
    row = []
    for P in terms.values():
        comm = (1j * (P @ op - op @ P)).simplify()
        row.append(expectation(psi, comm))
    return np.array(row)


def design_matrix(slopes: pd.DataFrame, n: int) -> tuple[np.ndarray, list[str]]:
    """Phi for the size-``n`` rows of a ``fit_slopes`` table.

    Returns (Phi, names): Phi has one row per (state, observable) row of
    ``slopes`` with ``n == n``, in the same order, and one column per name.
    """
    terms = coupling_terms(n)
    observables = select_observables(n, max_pair_distance=n)  # every pair, so any CSV label resolves
    rows = slopes[slopes["n"] == n]
    phi = np.array([feature_row(r.state, observables[r.observable], terms) for r in rows.itertuples()])
    return phi.reshape(len(rows), len(terms)), list(terms)
