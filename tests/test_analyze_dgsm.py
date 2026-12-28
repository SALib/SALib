from SALib.analyze import dgsm
from SALib.sample import finite_diff
from SALib.test_functions import Ishigami
from numpy.testing import assert_allclose
import numpy as np
import pytest


PROBLEM = {
    "num_vars": 3,
    "names": ["x1", "x2", "x3"],
    "bounds": [[-np.pi, np.pi]] * 3,
}


def test_dgsm_conf_does_not_depend_on_output_scale():
    # dgsm is unitless, so its confidence interval must not change when Y is scaled
    X = finite_diff.sample(PROBLEM, 1000, seed=1)
    Y = Ishigami.evaluate(X)

    Si = dgsm.analyze(PROBLEM, X, Y, seed=1)
    Si_scaled = dgsm.analyze(PROBLEM, X, 10 * Y, seed=1)

    assert_allclose(Si_scaled["dgsm"], Si["dgsm"])
    assert_allclose(Si_scaled["dgsm_conf"], Si["dgsm_conf"])


@pytest.mark.parametrize("mean", [0, 1, 10])
def test_dgsm_normal_inputs(mean):
    # For a linear model with normal inputs the bound sd**2 * vi / Var(Y) equals
    # the total Sobol' index: Var(a*x1 + b*x2) = (a*sd1)**2 + (b*sd2)**2
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[mean, 1.0], [mean, 2.0]],
        "dists": ["norm", "norm"],
    }
    X = finite_diff.sample(problem, 4096, seed=1)
    Si = dgsm.analyze(problem, X, X[:, 0] + X[:, 1], seed=1)

    assert_allclose(Si["dgsm"], [0.2, 0.8], rtol=0.02)
