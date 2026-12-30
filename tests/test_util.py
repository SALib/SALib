from pytest import raises
from numpy.testing import assert_equal, assert_allclose

import numpy as np
from scipy import stats
import pytest

from SALib.util import (
    read_param_file,
    _scale_samples,
    _unscale_samples,
    compute_groups_matrix,
)
from SALib.sample import latin


@pytest.fixture(scope="function")
def setup_param_file_group_dist(make_temporary_file):
    filename = make_temporary_file
    with open(filename, "w") as ofile:
        ofile.write("Test1 0.0 100.0 Group1 unif\n")
        ofile.write("Test2 5.0 51.0 Group1 triang\n")
        ofile.write("Test3 10.0 1.0 Group2 norm\n")
    return filename


@pytest.fixture(scope="function")
def setup_csv_param_file_space(make_temporary_file):
    filename = make_temporary_file
    with open(filename, "w") as ofile:
        ofile.write("Test 1,0.0,100.0\n")
        ofile.write("Test 2,5.0,51.0\n")
    return filename


@pytest.fixture(scope="function")
def setup_tab_param_file_espace_names(make_temporary_file):
    filename = make_temporary_file
    with open(filename, "w") as ofile:
        ofile.write("Test 1\t0.0\t100.0\n")
        ofile.write("Test 2\t5.0\t51.0\n")
    return filename


@pytest.fixture(scope="function")
def setup_csv_param_file_space_comments(make_temporary_file):
    filename = make_temporary_file
    with open(filename, "w") as ofile:
        ofile.write("# Here is a comment\n")
        ofile.write("'Test 1',0.0,100.0\n")
        ofile.write("'Test 2',5.0,51.0\n")
    return filename


def test_readfile(setup_function):
    """
    Tests a standard parameter file is read correctly
    """

    filename = setup_function
    pf = read_param_file(filename)

    assert_equal(pf["bounds"], [[0, 100], [5, 51]])
    assert_equal(pf["num_vars"], 2)
    assert_equal(pf["names"], ["Test1", "Test2"])


def test_readfile_group_dist(setup_param_file_group_dist):
    """
    Tests a parameter file with groups and distributions is read correctly
    """
    filename = setup_param_file_group_dist
    pf = read_param_file(filename)
    assert_equal(pf["bounds"], [[0, 100], [5, 51], [10, 1]])
    assert_equal(pf["num_vars"], 3)
    assert_equal(pf["names"], ["Test1", "Test2", "Test3"])
    assert_equal(pf["groups"], ["Group1", "Group1", "Group2"])
    assert_equal(pf["dists"], ["unif", "triang", "norm"])


def test_csv_readfile_with_whitespace(setup_csv_param_file_space):
    """
    A comma delimited parameter file with whitespace in the names
    """

    filename = setup_csv_param_file_space

    pf = read_param_file(filename)

    assert_equal(pf["bounds"], [[0, 100], [5, 51]])
    assert_equal(pf["num_vars"], 2)
    assert_equal(pf["names"], ["Test 1", "Test 2"])


def test_tab_readfile_whitespace(setup_tab_param_file_espace_names):
    """
    A tab delimited parameter file with whitespace in the names
    """

    filename = setup_tab_param_file_espace_names
    pf = read_param_file(filename)

    assert_equal(pf["bounds"], [[0, 100], [5, 51]])
    assert_equal(pf["num_vars"], 2)
    assert_equal(pf["names"], ["Test 1", "Test 2"])


def test_csv_readfile_comments(setup_csv_param_file_space_comments):
    """ """

    filename = setup_csv_param_file_space_comments

    pf = read_param_file(filename)

    print(pf["bounds"], pf["num_vars"], pf["names"])

    assert_equal(pf["bounds"], [[0, 100], [5, 51]])
    assert_equal(pf["num_vars"], 2)
    assert_equal(pf["names"], ["Test 1", "Test 2"])


@pytest.mark.parametrize("delimiter", [",", " ", "\t"])
@pytest.mark.parametrize(
    "comment",
    ["# comment\n", "# " + "text " * 300 + "\n"],
)
def test_readfile_comments_do_not_affect_dialect(tmp_path, delimiter, comment):
    """The parameter-file comments are ignored when detecting the delimiter."""
    filename = tmp_path / "params.txt"
    filename.write_text(
        comment
        + delimiter.join(["x1", "0", "1"])
        + "\n# another comment\n"
        + delimiter.join(["x2", "0", "2"])
        + "\n"
    )
    pf = read_param_file(filename)

    assert pf["names"] == ["x1", "x2"]
    assert pf["bounds"] == [[0, 1], [0, 2]]
    assert pf["num_vars"] == 2


# Test scale samples
def test_scale_samples():
    """
    Simple test to ensure that samples are correctly scaled
    """

    params = np.arange(0, 1.1, 0.1).repeat(2).reshape((11, 2))

    bounds = [[10, 20], [-10, 10]]

    desired = np.array([np.arange(10, 21, 1), np.arange(-10, 12, 2)], dtype=float).T
    _scale_samples(params, bounds)
    assert_allclose(params, desired, atol=1e-03, rtol=1e-03)


def test_unscale_samples():
    """
    Simple test to unscale samples back to [0,1] range
    """
    params = np.array([np.arange(10, 21, 1), np.arange(-10, 12, 2)], dtype=float).T
    bounds = [[10, 20], [-10, 10]]

    desired = np.arange(0, 1.1, 0.1).repeat(2).reshape((11, 2))
    _unscale_samples(params, bounds)
    assert_allclose(params, desired, atol=1e-03, rtol=1e-03)


def test_scale_samples_upper_lt_lower():
    """
    Raise ValueError if upper bound lower than lower bound
    """
    params = np.array([[0, 0], [0.1, 0.1], [0.2, 0.2]])
    bounds = [[10, 9], [-10, 10]]
    with raises(ValueError):
        _scale_samples(params, bounds)


def test_scale_samples_upper_eq_lower():
    """
    Raise ValueError if upper bound lower equal to lower bound
    """
    params = np.array([[0, 0], [0.1, 0.1], [0.2, 0.2]])
    bounds = [[10, 10], [-10, 10]]
    with raises(ValueError):
        _scale_samples(params, bounds)


def test_compute_groups_from_parameter_file():
    """
    Tests that a group file is read correctly
    """
    actual_matrix, actual_unique_names = compute_groups_matrix(
        ["Group 1", "Group 2", "Group 2"]
    )

    assert_equal(actual_matrix, np.array([[1, 0], [0, 1], [0, 1]], dtype=int))
    assert_equal(actual_unique_names, ["Group 1", "Group 2"])


def test_nonuniform_scale_samples_truncnorm():
    """
    Test the rescaling of samples for truncated normal distribution
    """
    problem = {
        "num_vars": 1,
        "dists": ["truncnorm"],
        "bounds": [[0, 3.14, 2, 1]],
        "names": ["x1"],
    }
    actual = latin.sample(problem, 10, seed=42)
    expected = np.array(
        [
            [2.48073814],
            [0.65022857],
            [1.67026181],
            [1.37431706],
            [1.57951576],
            [2.07713469],
            [0.94218613],
            [2.56430448],
            [2.24693093],
            [2.93899673],
        ]
    )
    np.testing.assert_allclose(actual, expected)


def test_nonuniform_scale_samples_logunif():
    """
    Test the rescaling of samples for logarithmic uniform  distribution
    """
    problem = {
        "num_vars": 1,
        "dists": ["logunif"],
        "bounds": [[1e-22, 1e-18]],
        "names": ["x1"],
    }
    actual = latin.sample(problem, 10000)
    rng = np.random.default_rng()
    x = stats.loguniform.rvs(size=100000, a=1e-22, b=1e-18, random_state=rng)
    res = stats.cramervonmises_2samp(actual[:, 0], x)
    zero_hypothesis_rejected = True
    if res.pvalue > 0.05:
        zero_hypothesis_rejected = False
    assert zero_hypothesis_rejected is False


@pytest.mark.parametrize(
    "bounds", [[-3, -1, 0.5], [-1, 3, 0.5], [1, 3, 0.0], [1, 3, 1.0]]
)
def test_nonuniform_scale_samples_triang_valid_bounds(bounds):
    """Negative ranges and peaks at either end of [0, 1] are valid."""
    problem = {
        "num_vars": 1,
        "dists": ["triang"],
        "bounds": [bounds],
        "names": ["x1"],
    }
    actual = latin.sample(problem, 100, seed=1)
    assert np.all(actual >= bounds[0]) and np.all(actual <= bounds[1])


@pytest.mark.parametrize(
    "bounds", [[1, 1, 0.5], [3, 1, 0.5], [1, 3, 1.5], [1, 3, -0.5], [3, 0.5]]
)
def test_nonuniform_scale_samples_triang_invalid_bounds(bounds):
    problem = {
        "num_vars": 1,
        "dists": ["triang"],
        "bounds": [bounds],
        "names": ["x1"],
    }
    with raises(ValueError):
        latin.sample(problem, 10)
