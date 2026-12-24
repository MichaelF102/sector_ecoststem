"""The planted leader has the strength it claims and leaves everything else alone."""

import numpy as np

import main as eco


def test_planted_leader_has_requested_strength():
    sim = np.random.default_rng(0).normal(0.01, 0.05, (20000, 4))
    out = eco.plant_leader(sim, 0.4, leader=0, followers=np.array([1, 2]), lag=2)
    lead = eco._corr_matrix(out[:-2], out[2:], "pearson")
    np.testing.assert_allclose(lead[0, [1, 2]], 0.4, atol=0.03)
    assert abs(lead[0, 3]) < 0.03
    np.testing.assert_array_equal(out[:, 3].round(12), sim[:, 3].round(12))
    np.testing.assert_allclose(out.std(axis=0), sim.std(axis=0), rtol=0.03)


def test_zero_strength_changes_nothing():
    sim = np.random.default_rng(0).normal(0, 0.05, (100, 3))
    np.testing.assert_allclose(eco.plant_leader(sim, 0.0, 0, np.array([1, 2]), 1), sim)
