import numpy as np
import pytest

from SALib.analyze import pawn
from SALib.util import read_param_file
from SALib import ProblemSpec
from SALib.test_functions import Ishigami


def test_analyze_pawn():
    param_file = "src/SALib/test_functions/params/Ishigami_groups.txt"
    problem = read_param_file(param_file)
    sp = ProblemSpec(problem)
    sp.sample_sobol(512).evaluate(Ishigami.evaluate).analyze_pawn()


@pytest.mark.parametrize("kwargs, expected", [({"S": 1}, 0.0), ({}, 0.625)])
def test_analyze_pawn_includes_maximum(kwargs, expected):
    problem = {"num_vars": 1, "names": ["x"], "bounds": [[0, 1]]}
    X = np.array([0.0, 0.25, 0.75, 1.0])[:, None]

    Si = pawn.analyze(problem, X, X[:, 0], **kwargs)

    np.testing.assert_allclose(Si["median"], [expected])


STATISTICS = ["minimum", "mean", "median", "maximum", "CV", "stdev"]


def _ishigami_sample(N=1000, seed=101):
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    rng = np.random.default_rng(seed)
    X = rng.uniform(-np.pi, np.pi, size=(N, 3))
    return problem, X, Ishigami.evaluate(X)


def test_pawn_no_confidence_intervals_by_default():
    problem, X, Y = _ishigami_sample()

    Si = pawn.analyze(problem, X, Y)

    assert list(Si.keys()) == STATISTICS + ["names"]


def test_pawn_confidence_intervals():
    problem, X, Y = _ishigami_sample()

    Si = pawn.analyze(problem, X, Y)
    Si_conf = pawn.analyze(problem, X, Y, num_resamples=50, seed=101)

    for name in STATISTICS:
        # Point estimates are not affected by the bootstrap
        np.testing.assert_array_equal(Si_conf[name], Si[name])

        conf = Si_conf[f"{name}_conf"]
        assert conf.shape == (3,)
        assert np.all(conf > 0)

    # x1 and x2 are clearly more influential than x3
    lower = Si_conf["median"] - Si_conf["median_conf"]
    upper = Si_conf["median"] + Si_conf["median_conf"]
    assert lower[0] > upper[2]
    assert lower[1] > upper[2]

    df = Si_conf.to_df()
    assert list(df.columns) == STATISTICS + [f"{name}_conf" for name in STATISTICS]


def test_pawn_confidence_intervals_seed():
    problem, X, Y = _ishigami_sample(N=300)

    Si_1 = pawn.analyze(problem, X, Y, num_resamples=10, seed=123)
    Si_2 = pawn.analyze(problem, X, Y, num_resamples=10, seed=123)
    Si_3 = pawn.analyze(problem, X, Y, num_resamples=10, seed=124)

    np.testing.assert_array_equal(Si_1["median_conf"], Si_2["median_conf"])
    assert not np.array_equal(Si_1["median_conf"], Si_3["median_conf"])


def test_pawn_confidence_level():
    problem, X, Y = _ishigami_sample(N=300)

    Si_90 = pawn.analyze(problem, X, Y, num_resamples=10, conf_level=0.9, seed=1)
    Si_99 = pawn.analyze(problem, X, Y, num_resamples=10, conf_level=0.99, seed=1)

    assert np.all(Si_90["median_conf"] < Si_99["median_conf"])


def test_pawn_confidence_intervals_narrow_with_sample_size():
    problem, X, Y = _ishigami_sample(N=4000)

    Si_small = pawn.analyze(problem, X[:250], Y[:250], num_resamples=50, seed=5)
    Si_large = pawn.analyze(problem, X, Y, num_resamples=50, seed=5)

    assert np.all(Si_large["median_conf"] < Si_small["median_conf"])


def test_pawn_confidence_intervals_groups():
    param_file = "src/SALib/test_functions/params/Ishigami_groups.txt"
    problem = read_param_file(param_file)
    sp = ProblemSpec(problem)
    sp.sample_sobol(256).evaluate(Ishigami.evaluate)
    sp.analyze_pawn(num_resamples=10, seed=101)

    n_groups = len(set(problem["groups"]))
    for name in STATISTICS:
        assert sp.analysis[name].shape == (n_groups,)
        assert sp.analysis[f"{name}_conf"].shape == (n_groups,)


@pytest.mark.parametrize("conf_level", [0, 1, 1.5, -0.1])
def test_pawn_invalid_confidence_level(conf_level):
    problem, X, Y = _ishigami_sample(N=100)

    with pytest.raises(RuntimeError):
        pawn.analyze(problem, X, Y, num_resamples=10, conf_level=conf_level)


def test_pawn_invalid_num_resamples():
    problem, X, Y = _ishigami_sample(N=100)

    with pytest.raises(ValueError):
        pawn.analyze(problem, X, Y, num_resamples=1)


@pytest.mark.parametrize("S", [1, 3, 10, 25])
def test_pawn_statistics_match_analyze(S):
    """The statistics used for the bootstrap agree with the point estimates."""
    rng = np.random.default_rng(42)
    N = 500
    X = np.column_stack(
        [
            rng.uniform(size=N),
            # Many ties, as found in bootstrap resamples
            rng.integers(0, 4, size=N).astype(float),
            rng.integers(0, 40, size=N).astype(float),
            # Nearly constant
            (rng.uniform(size=N) > 0.95).astype(float),
        ]
    )
    X[::50, 0] = np.nan
    # Ties in the outputs
    Y = np.round(X[:, 1] + np.sin(X[:, 2]) + rng.normal(size=N), 1)

    problem = {"num_vars": 4, "names": ["a", "b", "c", "d"]}
    Si = pawn.analyze(problem, X, Y, S=S)
    expected = np.column_stack([Si[name] for name in STATISTICS])

    np.testing.assert_allclose(pawn._pawn_statistics(X, Y, S), expected, atol=1e-12)


def test_pawn_statistics_match_analyze_resampled():
    problem, X, Y = _ishigami_sample(N=400)
    rows = np.random.default_rng(7).integers(400, size=400)
    X, Y = X[rows], Y[rows]

    Si = pawn.analyze(problem, X, Y)
    expected = np.column_stack([Si[name] for name in STATISTICS])

    np.testing.assert_allclose(pawn._pawn_statistics(X, Y, 10), expected, atol=1e-12)
