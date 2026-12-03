import numpy as np
import pytest
from numpy.testing import assert_allclose

from SALib.sample import finite_diff


def _perturbed_rows(X, D):
    """Split a finite_diff sample into base rows and their D perturbed rows."""
    X = X.reshape(-1, D + 1, D)
    return X[:, 0, :], X[:, 1:, :]


@pytest.mark.parametrize("as_array", [False, True])
def test_finite_diff_distribution_parameters_are_not_clipped(as_array):
    # For `norm`, `lognorm` and `weibull` the bounds are distribution
    # parameters (e.g. mean/stdev), not a range of allowed values, so no
    # clipping applies. `dists` may also be given as a numpy array.
    dists = ["norm", "lognorm", "weibull"]
    problem = {
        "num_vars": 3,
        "names": ["a", "b", "c"],
        "bounds": [[5.0, 2.0], [1.0, 0.5], [1.5, 1.0]],
        "dists": np.array(dists) if as_array else dists,
    }
    delta = 0.01

    X = finite_diff.sample(problem, 8, delta=delta, seed=1)
    base, perturbed = _perturbed_rows(X, 3)

    for j in range(3):
        expected = base.copy()
        expected[:, j] = base[:, j] * (1 + delta)
        assert_allclose(perturbed[:, j, :], expected)


@pytest.mark.parametrize(
    "dist, bounds",
    [
        ("unif", [1.0, 10.0]),
        ("logunif", [1.0, 10.0]),
        ("triang", [0.0, 10.0, 0.5]),
        ("truncnorm", [0.0, 10.0, 5.0, 2.0]),
    ],
)
def test_finite_diff_bounded_distributions_are_clipped(dist, bounds):
    problem = {
        "num_vars": 1,
        "names": ["a"],
        "bounds": [bounds],
        "dists": [dist],
    }

    # delta=1.0 doubles the base value, so values above the upper bound
    # must be clipped to it.
    X = finite_diff.sample(problem, 16, delta=1.0, seed=1)

    assert X.min() >= bounds[0]
    assert X.max() <= bounds[1]
    assert np.any(X == bounds[1])


def test_finite_diff_default_uniform_bounds_are_clipped():
    problem = {"num_vars": 2, "names": ["a", "b"], "bounds": [[1.0, 10.0]] * 2}

    X = finite_diff.sample(problem, 16, delta=1.0, seed=1)

    assert X.min() >= 1.0
    assert X.max() <= 10.0
    assert np.any(X == 10.0)
