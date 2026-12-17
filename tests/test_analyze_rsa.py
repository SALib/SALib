import numpy as np
import pytest

from SALib.analyze import rsa
from SALib.sample import latin
from SALib.test_functions import Ishigami


@pytest.mark.parametrize("bins", [10, 49, 98])
def test_analyze_rsa_bins(bins):
    # np.arange(0.0, 1.0, 1 / bins) returns bins + 1 values for 49 and 98
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    X = latin.sample(problem, 500, seed=1)
    Y = Ishigami.evaluate(X)

    Si = rsa.analyze(problem, X, Y, bins=bins)

    assert len(Si["bins"]) == bins
    assert len(Si["x1"]) == bins
    assert Si.to_df().shape[0] == bins
