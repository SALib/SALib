"""Tests for Radial OAT using Sobol sampling"""

from numpy.testing import assert_allclose
import numpy as np

from SALib.sample.radial.radial_sobol import sample as r_sample
from SALib.analyze.sobol_jansen import analyze as j_analyze

from SALib.test_functions import Sobol_G
from test_setup import setup_G10, setup_G4


def test_radial_jansen_G4():
    """Calculate and compare analytic values against reported ST values for G*4.

    We use the values for `a` and `alpha` from [1], but note that the analytic values
    provided in the paper are incorrect.

    References
    ----------
    .. [1] Campolongo, F., Saltelli, A., Cariboni, J., 2011.
           From screening to quantitative sensitivity analysis: A unified approach.
           Computer Physics Communications 182, 978–988.
           https://www.sciencedirect.com/science/article/pii/S0010465510005321
           DOI: 10.1016/j.cpc.2010.12.039
    """
    num_sample_sets = 12500
    problem, alpha, a, analytic_vals = setup_G4()

    delta = np.random.RandomState(101).rand(20)
    r_X = r_sample(problem, num_sample_sets, seed=101)
    r_Y = Sobol_G.evaluate(r_X, a, alpha=alpha, delta=delta)

    g4_result = j_analyze(problem, r_Y, num_sample_sets, num_resamples=1000, seed=101)
    ST_res = g4_result["ST"].round(4)

    assert_allclose(analytic_vals, ST_res, atol=0.04, rtol=0.04)

    num_analytic = len(np.where(analytic_vals > 0.05)[0])
    assert num_analytic == 4, "Expected 4 analytic values, but only found {}".format(
        num_analytic
    )

    assert np.array_equal(
        np.where(analytic_vals > 0.05), np.where(ST_res > 0.05)
    ), "Mismatch in identified vs expected sensitive parameters."


def test_radial_jansen_G10():
    """Calculate and compare analytic values against reported ST values for G*10.

    We use the values for `a` and `alpha` from [1], but note that the analytic values
    provided in the paper are incorrect.

    References
    ----------
    .. [1] Campolongo, F., Saltelli, A., Cariboni, J., 2011.
           From screening to quantitative sensitivity analysis: A unified approach.
           Computer Physics Communications 182, 978–988.
           https://www.sciencedirect.com/science/article/pii/S0010465510005321
           DOI: 10.1016/j.cpc.2010.12.039
    """
    num_sample_sets = 17500
    problem, alpha, a, analytic_vals = setup_G10()

    delta = np.random.RandomState(101).rand(20)
    r_X = r_sample(problem, num_sample_sets, seed=101)
    r_Y = Sobol_G.evaluate(r_X, a, alpha=alpha, delta=delta)

    g10_result = j_analyze(problem, r_Y, num_sample_sets, num_resamples=1000, seed=101)
    ST_res = g10_result["ST"].round(4)

    assert_allclose(analytic_vals, ST_res, atol=0.04, rtol=0.04)

    num_analytic = len(np.where(analytic_vals > 0.05)[0])
    assert num_analytic == 10, "Expected 10 analytic values, but only found {}".format(
        num_analytic
    )

    assert np.array_equal(
        np.where(analytic_vals > 0.05), np.where(ST_res > 0.05)
    ), "Mismatch in identified vs expected sensitive parameters."


def test_radial_jansen_conf_bootstrap():
    """ST_conf must not depend on num_resamples and must match the
    sampling spread of ST across independent designs."""
    from SALib.sample.radial.radial_mc import sample as rmc_sample
    from SALib.test_functions import Ishigami

    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    N = 500
    X = rmc_sample(problem, N, seed=1)
    Y = Ishigami.evaluate(X)

    conf_small = j_analyze(problem, Y, N, num_resamples=200, seed=1)["ST_conf"]
    conf_large = j_analyze(problem, Y, N, num_resamples=5000, seed=1)["ST_conf"]
    assert np.allclose(conf_small, conf_large, rtol=0.25)

    # 1.96 * sd of ST over 200 independent designs (N=500, Ishigami)
    # is about [0.112, 0.076, 0.040].
    assert np.allclose(conf_large, [0.112, 0.076, 0.040], rtol=0.35)

    # A single parameter must give a finite interval.
    p1 = {"num_vars": 1, "names": ["x"], "bounds": [[0, 1]]}
    X1 = rmc_sample(p1, 200, seed=0)
    conf = j_analyze(p1, X1[:, 0] ** 2, 200, seed=0)["ST_conf"]
    assert np.all(np.isfinite(conf)) and np.all(conf > 0)


if __name__ == "__main__":
    test_radial_jansen_G4()
    test_radial_jansen_G10()
