import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector

from src.analysis import fit_line, fit_slopes
from src.dataset import generate_dynamics_dataset
from src.dataset.dynamics import select_observables
from src.hamiltonian import build_hamiltonian
from src.solvers import expectation


def _exact_slope(H, state_code, op):
    """d<O>/dt at t=0 is i<[H, O]> in the initial state."""
    psi = Statevector.from_label(state_code[::-1])
    return expectation(psi, 1j * (H @ op - op @ H))


def test_fit_line_recovers_known_line():
    t = np.linspace(0, 1, 11)
    y, y_err, a = fit_line(t, 0.3 + 2.0 * t, np.full_like(t, 0.01))
    assert (y, a) == (pytest.approx(2.0), pytest.approx(0.3))
    assert y_err > 0


def test_fit_line_error_bar_matches_scatter():
    # Refit many noisy lines: the spread of fitted slopes should match y_stderr.
    rng = np.random.default_rng(0)
    t, sigma = np.linspace(0, 0.3, 4), 0.02
    fits = [fit_line(t, 1 - 0.5 * t + rng.normal(0, sigma, 4), np.full(4, sigma)) for _ in range(3000)]
    slopes = np.array([f[0] for f in fits])
    assert slopes.mean() == pytest.approx(-0.5, abs=0.005)
    assert slopes.std() == pytest.approx(fits[0][1], rel=0.05)


def test_slopes_match_first_order_physics():
    # Noise-free, very short times: fitted slopes should equal i<[H, O]>.
    # Curvature still biases a line fit by ~ m''(0) * t_max / 2 (about 0.016 at
    # t_max = 0.004 here), so the times are kept tiny to test the fit itself.
    times = [0.0, 1e-4, 2e-4]
    data, _ = generate_dynamics_dataset(
        "lr_ising", sizes=[3], times=times, states_per_size=4, shots=None, dt=1e-4, seed=0
    )
    slopes = fit_slopes(data, t_max=2e-4)
    H = build_hamiltonian("lr_ising", 3)
    obs = select_observables(3)
    for row in slopes.itertuples():
        assert row.slope == pytest.approx(_exact_slope(H, row.state, obs[row.observable]), abs=2e-3)
    assert (slopes["n_points"] == 3).all()


def test_couplings_invisible_from_all_zero_state():
    # From |000>, ZZ couplings and the X field leave every <Z_k> flat at first order.
    H = build_hamiltonian("lr_ising", 3)
    obs = select_observables(3)
    for k in range(3):
        assert _exact_slope(H, "000", obs[f"z_{k}"]) == pytest.approx(0)
    # From a |+> qubit, the ZZ couplings rotate it in the XY plane: <Y> moves at first order.
    assert _exact_slope(H, "0+0", obs["y_1"]) != pytest.approx(0)


def test_fit_slopes_uses_only_short_times():
    data = pd.DataFrame({
        "n": 2, "setting_id": 0, "state": "00", "observable": "z_0",
        "t": [0.0, 0.1, 0.2, 5.0], "value": [1.0, 1.1, 1.2, -99.0], "stderr": 0.01,
    })
    out = fit_slopes(data, t_max=0.2)
    assert out.loc[0, "slope"] == pytest.approx(1.0)
    assert out.loc[0, "n_points"] == 3
