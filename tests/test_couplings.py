import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector

from src.analysis import fit_couplings, fit_slopes
from src.dataset import generate_dynamics_dataset
from src.dataset.dynamics import random_states, select_observables
from src.hamiltonian import lr_ising_from_couplings
from src.solvers import expectation

N = 4


def _truth(epsilon=0.3, seed=1):
    """True couplings J (dict) and field h for an lr_ising system with deviations."""
    _, truth = generate_dynamics_dataset(
        "lr_ising", sizes=[N], times=[0.0], states_per_size=1, shots=None, epsilon=epsilon, seed=seed
    )
    J = {(p["i"], p["j"]): p["J"] for p in truth["couplings"][0]["pairs"]}
    return J, truth["settings"][0]["h"]


def _true_value(name, J, h):
    return J[tuple(map(int, name.split("_")[1:]))] if name.startswith("J") else h


def _exact_slopes(J, h, states, sigma=0.0):
    """Slopes table with y = i<[H, O]> in every (state, observable), stderr = sigma."""
    H = lr_ising_from_couplings(N, J, h)
    rows = []
    for s in states:
        psi = Statevector.from_label(s[::-1])
        for name, op in select_observables(N).items():
            rows.append((N, 0, s, name, expectation(psi, 1j * (H @ op - op @ H)), sigma))
    return pd.DataFrame(rows, columns=["n", "setting_id", "state", "observable", "slope", "slope_stderr"])


def test_exact_slopes_recover_every_coupling():
    J, h = _truth()
    states = random_states(N, 12, np.random.default_rng(0))
    fit = fit_couplings(_exact_slopes(J, h, states), N)
    assert len(fit) == 6 + 4
    for r in fit.itertuples():
        assert r.value == pytest.approx(_true_value(r.name, J, h), abs=1e-8)


def test_noisy_slopes_land_within_error_bars():
    J, h = _truth()
    sigma = 0.02
    slopes = _exact_slopes(J, h, random_states(N, 20, np.random.default_rng(0)), sigma)
    slopes["slope"] += np.random.default_rng(5).normal(0, sigma, len(slopes))
    fit = fit_couplings(slopes, N)

    pulls = (fit["value"] - [_true_value(nm, J, h) for nm in fit["name"]]) / fit["stderr"]
    assert np.all(fit["stderr"] > 0)
    assert np.all(np.abs(pulls) < 4)  # every coupling within 4 error bars
    assert 0.3 < np.std(pulls) < 2.0  # error bars are about the right size


def test_too_few_states_raises():
    J, h = _truth()
    with pytest.raises(ValueError, match="Not enough data"):
        fit_couplings(_exact_slopes(J, h, ["+0r1"]), N)


def test_pair_never_mixed_is_invisible():
    # J_1_2 only moves a slope when one of sites 1, 2 is a Z state (0/1) and the
    # other is an X/Y state. These states never mix them, so J_1_2 can't be fitted.
    J, h = _truth()
    states = ["l--1", "1000", "1r-l", "--lr", "---l", "1rr0", "+l-0", "rrl1"]
    with pytest.raises(ValueError, match="rank 9"):
        fit_couplings(_exact_slopes(J, h, states), N)


def test_missing_size_raises():
    J, h = _truth()
    with pytest.raises(ValueError, match="No slopes"):
        fit_couplings(_exact_slopes(J, h, ["+0r1"]), 5)


def test_end_to_end_from_short_time_dataset():
    # Generator -> fit_slopes -> fit_couplings, with no shot noise and very short times.
    data, truth = generate_dynamics_dataset(
        "lr_ising", sizes=[N], times=[0.0, 0.002, 0.004], states_per_size=12,
        shots=None, epsilon=0.3, seed=1,
    )
    J = {(p["i"], p["j"]): p["J"] for p in truth["couplings"][0]["pairs"]}
    h = truth["settings"][0]["h"]
    fit = fit_couplings(fit_slopes(data, t_max=0.004), N)
    for r in fit.itertuples():
        assert r.value == pytest.approx(_true_value(r.name, J, h), abs=0.02)
