"""Regression tests for the enhanced_hdmr analyzer.

Covers https://github.com/SALib/SALib/issues/642, where ``analyze()`` with
``max_order=1`` raised ``AttributeError: 'CoreParams' object has no
attribute 'S'`` inside ``_finalize``, and the related third-order indexing
bug which read ``hdmr.nc3`` (an integer count) instead of ``hdmr.gamma``
(the array of three-factor combinations).
"""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_less

from SALib.analyze import enhanced_hdmr
from SALib.sample import latin


def _sample(problem, seed=101, n=300):
    X = latin.sample(problem, n, seed=seed)
    y = np.random.default_rng(seed).standard_normal(len(X))
    return X, y


def test_enhanced_hdmr_max_order_one():
    """max_order=1 should not raise and ST should equal S (#642)."""
    problem = {
        "num_vars": 4,
        "names": ["x_1", "x_2", "x_3", "x_4"],
        "bounds": [[0.0, 1.0]] * 4,
    }
    X, y = _sample(problem)

    Si = enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=1,
        alpha=0.95,
        print_to_console=False,
        seed=101,
    )

    # With first-order terms only, total sensitivity equals first-order
    # sensitivity for every factor.
    assert_allclose(Si["ST"], Si["S"][: problem["num_vars"]])
    assert_allclose(Si["ST_conf"], Si["S_conf"][: problem["num_vars"]])


def test_enhanced_hdmr_max_order_one_prints_total(capsys):
    """Console output for max_order=1 should include total sensitivities."""
    problem = {
        "num_vars": 3,
        "names": ["x_1", "x_2", "x_3"],
        "bounds": [[0.0, 1.0]] * 3,
    }
    X, y = _sample(problem)

    enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=1,
        alpha=0.95,
        print_to_console=True,
        seed=101,
    )

    out = capsys.readouterr().out
    # Each factor row should report four indices with confidence intervals
    # (Sa, Sb, S, ST); rows without ST have only three parenthesised values.
    factor_rows = [ln for ln in out.splitlines() if ln.startswith("x_")]
    assert len(factor_rows) == problem["num_vars"]
    assert all(row.count("(") == 4 for row in factor_rows)


def test_enhanced_hdmr_max_order_three():
    """max_order=3 should not raise and ST should be >= first-order S."""
    problem = {
        "num_vars": 4,
        "names": ["x_1", "x_2", "x_3", "x_4"],
        "bounds": [[0.0, 1.0]] * 4,
    }
    X, y = _sample(problem)

    Si = enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=3,
        alpha=0.95,
        print_to_console=False,
        seed=101,
    )

    d = problem["num_vars"]
    assert np.all(np.isfinite(Si["ST"][:d]))
    # Total sensitivity of a factor must be at least its first-order index
    assert_array_less(Si["S"][:d], Si["ST"][:d] + 1e-12)


def test_enhanced_hdmr_max_order_three_two_factors():
    """max_order=3 with only two factors should degrade gracefully.

    There are no three-factor combinations, so the combinations array is
    empty; it must remain a 2D (0, 3) array for the index lookups in
    ``_finalize`` to work.
    """
    problem = {
        "num_vars": 2,
        "names": ["x_1", "x_2"],
        "bounds": [[0.0, 1.0]] * 2,
    }
    X, y = _sample(problem)

    Si = enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=3,
        alpha=0.95,
        print_to_console=False,
        seed=101,
    )

    assert np.all(np.isfinite(Si["ST"][: problem["num_vars"]]))


def test_enhanced_hdmr_max_order_two():
    """Sanity check that the previously working second-order path is intact."""
    problem = {
        "num_vars": 3,
        "names": ["x_1", "x_2", "x_3"],
        "bounds": [[0.0, 1.0]] * 3,
    }
    X, y = _sample(problem)

    Si = enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=2,
        alpha=0.95,
        print_to_console=False,
        seed=101,
    )

    d = problem["num_vars"]
    assert np.all(np.isfinite(Si["ST"][:d]))
    assert_array_less(Si["S"][:d], Si["ST"][:d] + 1e-12)


def test_analyze_does_not_mutate_problem():
    """``analyze`` must not append interaction names to the caller's problem.

    ``Si["Term"]`` used to alias ``problem["names"]`` by reference, so the
    subsequent ``Si["Term"].extend(...)`` calls for second- and third-order
    terms leaked ``"x_1/x_2"``-style names into the caller's dict. A second
    call then saw a length mismatch and raised a misleading ``ValueError``
    about the number of dimensions in ``X``.
    """
    problem = {
        "num_vars": 3,
        "names": ["x_1", "x_2", "x_3"],
        "bounds": [[0.0, 1.0]] * 3,
    }
    original_names = list(problem["names"])
    X, y = _sample(problem)

    Si = enhanced_hdmr.analyze(
        problem,
        X,
        y,
        max_order=2,
        alpha=0.95,
        print_to_console=False,
        seed=101,
    )

    # The caller's dict must be untouched ...
    assert problem["names"] == original_names
    # ... while the returned terms still include the interaction terms.
    assert len(Si["Term"]) > len(original_names)
    assert "x_1/x_2" in Si["Term"]


def test_enhanced_hdmr_max_order_three_without_extended_base():
    """The third-order backfitting path (extended_base=False) must run.

    On a full 7**3 factorial of integers -3..3, y = x1 + x1*x2*x3 has
    Var(x1) = 4 and Var(x1*x2*x3) = 4**3, so S1 = 4/68 and S123 = 64/68.
    """
    X = np.array(list(product(np.arange(-3.0, 4.0), repeat=3)))
    y = X[:, 0] + X.prod(axis=1)

    Si = enhanced_hdmr.analyze(
        {},
        X,
        y,
        max_order=3,
        poly_order=1,
        bootstrap=2,
        subset=len(X),
        extended_base=False,
        print_to_console=False,
        seed=101,
    )

    assert Si["Term"][-1] == "x_0/x_1/x_2"
    assert_allclose(Si["S"][[0, -1]], [4 / 68, 64 / 68], atol=0.01)
