import numpy as np
import pytest

from SALib.analyze import pawn
from SALib.util import read_param_file
from SALib import ProblemSpec
from SALib.sample import latin
from SALib.test_functions import Ishigami


def test_analyze_pawn():
    param_file = "src/SALib/test_functions/params/Ishigami_groups.txt"
    problem = read_param_file(param_file)
    sp = ProblemSpec(problem)
    sp.sample_sobol(512).evaluate(Ishigami.evaluate).analyze_pawn()


@pytest.mark.parametrize("S", [6, 9, 21])
def test_analyze_pawn_quantile_levels(S):
    # np.arange(0, 1 + 1 / S, 1 / S) returns S + 2 levels for these S,
    # the last one above 1
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    X = latin.sample(problem, 500, seed=1)
    Y = Ishigami.evaluate(X)

    Si = pawn.analyze(problem, X, Y, S=S, seed=1)

    assert np.all(np.isfinite(Si["median"]))


@pytest.mark.parametrize("kwargs, expected", [({"S": 1}, 0.0), ({}, 0.625)])
def test_analyze_pawn_includes_maximum(kwargs, expected):
    problem = {"num_vars": 1, "names": ["x"], "bounds": [[0, 1]]}
    X = np.array([0.0, 0.25, 0.75, 1.0])[:, None]

    Si = pawn.analyze(problem, X, X[:, 0], **kwargs)

    np.testing.assert_allclose(Si["median"], [expected])


@pytest.mark.parametrize("S", [98, 107])
def test_analyze_pawn_last_level_is_one(S):
    # np.arange ended the levels at 0.9999999999999999 for these S
    X = np.arange(1000.0)[:, None]
    Y = (X[:, 0] == X.max()).astype(float)
    problem = {"num_vars": 1, "names": ["x"], "bounds": [[0, 999]]}

    Si = pawn.analyze(problem, X, Y, S=S)

    assert Si["maximum"][0] > 0.05
