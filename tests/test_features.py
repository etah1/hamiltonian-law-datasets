import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector

from src.analysis import coupling_terms, design_matrix, feature_row
from src.dataset import generate_dynamics_dataset
from src.dataset.dynamics import select_observables
from src.hamiltonian import build_hamiltonian, lr_ising_from_couplings
from src.solvers import expectation


def _exact_slope(H, state_code, op):
    """d<O>/dt at t=0 is i<[H, O]> in the initial state."""
    psi = Statevector.from_label(state_code[::-1])
    return expectation(psi, 1j * (H @ op - op @ H))


def _true_vector(names, J, h):
    """Coefficient vector c in Phi's column order."""
    return np.array([J[tuple(map(int, nm.split("_")[1:]))] if nm.startswith("J") else h for nm in names])


def test_coupling_terms_count_and_order():
    names = list(coupling_terms(4))
    assert len(names) == 4 * 3 // 2 + 4  # every pair + every site
    assert names[:3] == ["J_0_1", "J_0_2", "J_0_3"] and names[-1] == "h_3"


def test_single_feature_by_hand():
    # i[Z_0 Z_1, Y_0] = 2 X_0 Z_1, and in "+0" <X_0> = <Z_1> = 1, so the entry is 2.
    terms = coupling_terms(2)
    row = feature_row("+0", select_observables(2)["y_0"], terms)
    assert row[list(terms).index("J_0_1")] == pytest.approx(2.0)


def test_phi_times_true_couplings_gives_exact_slopes():
    # Phi c_true must reproduce i<[H, O]> for every (state, observable).
    n = 4
    _, truth = generate_dynamics_dataset(
        "lr_ising", sizes=[n], times=[0.0], states_per_size=6, shots=None, epsilon=0.3, seed=1
    )
    entry = truth["couplings"][0]
    J = {(p["i"], p["j"]): p["J"] for p in entry["pairs"]}
    h = truth["settings"][0]["h"]
    H = lr_ising_from_couplings(n, J, h)

    obs = select_observables(n)
    states = ["+0r1", "0000", "-l+0", "r+-1"]
    slopes = pd.DataFrame(
        [(n, 0, s, o) for s in states for o in obs], columns=["n", "setting_id", "state", "observable"]
    )
    phi, names = design_matrix(slopes, n)
    assert phi.shape == (len(slopes), len(names))

    predicted = phi @ _true_vector(names, J, h)
    exact = [_exact_slope(H, r.state, obs[r.observable]) for r in slopes.itertuples()]
    assert predicted == pytest.approx(exact, abs=1e-10)


def test_design_matrix_only_uses_requested_size():
    slopes = pd.DataFrame({"n": [2, 3], "setting_id": 0, "state": ["+0", "+00"], "observable": "y_0"})
    phi, names = design_matrix(slopes, 3)
    assert phi.shape == (1, len(names))
