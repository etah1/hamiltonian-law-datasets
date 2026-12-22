import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector

from src.analysis import fit_couplings, fit_power_law, fit_slopes
from src.dataset import generate_dynamics_dataset
from src.dataset.dynamics import random_states, select_observables
from src.hamiltonian import lr_ising_couplings, lr_ising_from_couplings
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


# --------------------------------------------------------------------------- #
# fit_power_law: from individual couplings back to J0, alpha, h
# --------------------------------------------------------------------------- #
def _couplings_table(J, h, n, sigma=0.0):
    """A table shaped like fit_couplings output, from known couplings."""
    rows = [(f"J_{i}_{j}", v, sigma) for (i, j), v in J.items()]
    rows += [(f"h_{k}", h, sigma) for k in range(n)]
    return pd.DataFrame(rows, columns=["name", "value", "stderr"])


def test_power_law_exact_couplings():
    law = fit_power_law(_couplings_table(lr_ising_couplings(6), 1.0, 6))
    assert law["J0"] == pytest.approx(1.0, abs=1e-8)
    assert law["alpha"] == pytest.approx(1.3, abs=1e-8)
    assert law["h"] == pytest.approx(1.0, abs=1e-12)


def test_power_law_noisy_couplings_within_error_bars():
    n, sigma = 8, 0.02
    table = _couplings_table(lr_ising_couplings(n), 1.0, n, sigma)
    table["value"] += np.random.default_rng(3).normal(0, sigma, len(table))
    law = fit_power_law(table)
    assert abs(law["J0"] - 1.0) < 4 * law["J0_stderr"]
    assert abs(law["alpha"] - 1.3) < 4 * law["alpha_stderr"]
    assert abs(law["h"] - 1.0) < 4 * law["h_stderr"]
    assert 0.3 < law["chi2_red"] < 2.5  # couplings follow the law within noise


def test_power_law_flags_epsilon_scatter():
    # Couplings that deviate from the law by 20% with tiny noise: the fit still
    # lands near J0 = 1, alpha = 1.3, but chi2_red shows they don't follow the law.
    n, sigma = 8, 0.001
    J = {k: v * (1 + 0.2 * x) for (k, v), x in
         zip(lr_ising_couplings(n).items(), np.random.default_rng(4).standard_normal(28))}
    law = fit_power_law(_couplings_table(J, 1.0, n, sigma))
    assert law["J0"] == pytest.approx(1.0, abs=0.15)
    assert law["alpha"] == pytest.approx(1.3, abs=0.3)
    assert law["chi2_red"] > 100


def test_power_law_handles_negative_couplings():
    # Far pairs can come out negative at low shots; the fit must not crash.
    table = _couplings_table(lr_ising_couplings(5), 1.0, 5, 0.1)
    table.loc[table["name"] == "J_0_4", "value"] = -0.05
    law = fit_power_law(table)
    assert np.isfinite(law["J0"]) and np.isfinite(law["alpha"])


def test_power_law_needs_two_distances():
    with pytest.raises(ValueError, match="2 or more distances"):
        fit_power_law(_couplings_table(lr_ising_couplings(2), 1.0, 2))


def test_full_baseline_from_dataset_to_law():
    # Generator -> fit_slopes -> fit_couplings -> fit_power_law, no shot noise.
    n = 5
    data, _ = generate_dynamics_dataset(
        "lr_ising", sizes=[n], times=[0.0, 0.002, 0.004], states_per_size=16,
        shots=None, seed=2,
    )
    law = fit_power_law(fit_couplings(fit_slopes(data, t_max=0.004), n))
    assert law["J0"] == pytest.approx(1.0, abs=0.03)
    assert law["alpha"] == pytest.approx(1.3, abs=0.05)
    assert law["h"] == pytest.approx(1.0, abs=0.03)
