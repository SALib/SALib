import numpy as np
import pytest
from numpy.testing import assert_allclose

from SALib.sample import latin
from SALib.analyze import discrepancy
from SALib.test_functions import Ishigami


def test_discrepancy():
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    X = latin.sample(problem, 1_000, seed=42)
    Y = Ishigami.evaluate(X)
    Si = discrepancy.analyze(problem, X, Y)

    assert_allclose(Si["s_discrepancy"], [0.33, 0.33, 0.33], atol=5e-3)


@pytest.mark.parametrize(
    "dist, bounds",
    [
        ("unif", [2.0, 5.0]),
        ("logunif", [1e-3, 1e3]),
        ("triang", [1.0, 3.0, 0.25]),
        ("norm", [10.0, 2.0]),
        ("truncnorm", [-1.0, 4.0, 0.5, 2.0]),
        ("lognorm", [0.5, 1.5]),
        ("weibull", [2.0, 3.0]),
        ("weibull", [2.0, 3.0, 1.0]),
    ],
)
def test_discrepancy_nonuniform_inputs(dist, bounds):
    # Only the uniformity of the inputs matters, so the indices must be those of
    # the same samples before they were scaled to the distribution
    uniform = {"num_vars": 2, "names": ["x1", "x2"], "bounds": [[0, 1], [0, 1]]}
    problem = {**uniform, "bounds": [bounds, [0, 1]], "dists": [dist, "unif"]}
    U = latin.sample(uniform, 500, seed=42)
    X = latin.sample(problem, 500, seed=42)
    Y = U[:, 1] ** 2  # x1 has no effect

    expected = discrepancy.analyze(uniform, U, Y)["s_discrepancy"]
    actual = discrepancy.analyze(problem, X, Y)["s_discrepancy"]

    assert_allclose(actual, expected, rtol=1e-6)
    assert actual[0] < actual[1]
