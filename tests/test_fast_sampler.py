import numpy as np
import pytest

from SALib.analyze import fast
from SALib.sample import fast_sampler


def _problem(num_vars):
    return {
        "num_vars": num_vars,
        "names": [f"x{i}" for i in range(num_vars)],
        "bounds": [[0.0, 1.0]] * num_vars,
    }


def test_factors_sharing_a_frequency_have_different_samples():
    """With 20 factors and N=1000 some factors have to share a frequency."""
    N = 1000
    X = fast_sampler.sample(_problem(20), N, seed=101)

    for curve in np.split(X, 20):
        assert np.unique(curve.round(9), axis=1).shape[1] == 20


@pytest.mark.parametrize("signs", [(1.0, 1.0), (1.0, -1.0)])
def test_additive_model_when_factors_share_a_frequency(signs):
    """The indices of an additive model with D equal effects are all 1/D."""
    num_vars = 20
    problem = _problem(num_vars)
    weights = np.resize(signs, num_vars)

    S1, ST = [], []
    for seed in range(10):
        X = fast_sampler.sample(problem, 1000, seed=seed)
        Si = fast.analyze(problem, X @ weights, num_resamples=2, seed=101)
        S1.append(Si["S1"])
        ST.append(Si["ST"])

    np.testing.assert_allclose(np.mean(S1, axis=0), 1 / num_vars, rtol=0.2)
    np.testing.assert_allclose(np.mean(ST, axis=0), 1 / num_vars, rtol=0.2)
