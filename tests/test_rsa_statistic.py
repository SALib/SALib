import numpy as np
import pytest
from scipy.stats import cramervonmises_2samp

from SALib.analyze import rsa


def _statistic(values, sel):
    return rsa._cvm_statistic(values, sel, rsa._rank_sorted(values))


@pytest.mark.parametrize("decimals", [0, 1, 15], ids=["ties", "some-ties", "distinct"])
@pytest.mark.parametrize("n_sel", [2, 25, 498])
def test_cvm_statistic_matches_scipy(monkeypatch, decimals, n_sel):
    rng = np.random.default_rng(101)
    values = rng.normal(size=500).round(decimals)
    sel = rng.permutation(500) < n_sel
    expected = cramervonmises_2samp(values[sel], values[~sel]).statistic

    # The p-value is what makes the SciPy call slow, so it should not be used here
    monkeypatch.delattr(rsa, "cramervonmises_2samp")

    np.testing.assert_allclose(_statistic(values, sel), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "values",
    [
        np.array([0.1, 0.2, 0.3]),  # leaves one unselected value
        np.array([0.1, 0.2, np.nan, 0.4]),
        np.array([0.1, 0.2, np.inf, 0.4]),
        np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
    ],
    ids=["single", "nan", "inf", "float32"],
)
def test_cvm_statistic_defers_to_scipy(monkeypatch, values):
    calls = []

    class Result:
        statistic = 0.5

    def scipy_call(x, y):
        calls.append((x, y))
        return Result

    monkeypatch.setattr(rsa, "cramervonmises_2samp", scipy_call)
    sel = np.arange(values.size) < 2

    assert _statistic(values, sel) == 0.5
    np.testing.assert_array_equal(calls[0][0], values[:2])
    np.testing.assert_array_equal(calls[0][1], values[2:])


@pytest.mark.parametrize("target", ["X", "Y"])
def test_rsa_matches_scipy(monkeypatch, target):
    rng = np.random.default_rng(101)
    X = rng.random((200, 3)).round(2)
    y = (X @ [1.0, 2.0, 4.0]).round(1)

    result = rsa.rsa(X, y, bins=5, target=target)
    assert np.isfinite(result).all()

    def scipy_statistic(values, sel, ranked):
        return cramervonmises_2samp(values[sel], values[~sel]).statistic

    monkeypatch.setattr(rsa, "_cvm_statistic", scipy_statistic)
    expected = rsa.rsa(X, y, bins=5, target=target)

    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_rsa_mismatched_lengths():
    X = np.random.default_rng(101).random((50, 2))

    with pytest.raises(IndexError):
        rsa.rsa(X, np.arange(60.0), bins=5, target="Y")
