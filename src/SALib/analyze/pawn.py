from typing import Dict

import numpy as np
from scipy.stats import ks_2samp, norm

from . import common_args
from ..util import (
    read_param_file,
    ResultDict,
    extract_group_names,
    compute_groups_matrix,
    _group_metric,
    handle_seed,
)


def analyze(
    problem: Dict,
    X: np.ndarray,
    Y: np.ndarray,
    S: int = 10,
    print_to_console: bool = False,
    seed: int | None = None,
    num_resamples: int | None = None,
    conf_level: float = 0.95,
):
    """Performs PAWN sensitivity analysis.

    The PAWN method [1] is a moment-independent approach to Global Sensitivity
    Analysis (GSA). It is described as producing robust results at relatively
    low sample sizes (see [2]) for the purpose of factor ranking and screening.

    The distribution of model outputs is examined rather than
    their variation as is typical in other common GSA approaches. The PAWN
    method further distinguishes itself from other moment-independent
    approaches by characterizing outputs by their cumulative distribution
    function (CDF) as opposed to their probability distribution function.
    As the CDF for a given random variable is typically normally distributed,
    PAWN can be more appropriately applied when outputs are highly-skewed or
    multi-modal, for which variance-based methods may produce unreliable
    results.

    PAWN characterizes the relationship between inputs and outputs by
    quantifying the variation in the output distributions after conditioning
    an input. A factor is deemed non-influential if distributions coincide at
    all ``S`` conditioning intervals. The Kolmogorov-Smirnov statistic is used
    as a measure of distance between the distributions.

    This implementation reports the PAWN index at the min, mean, median, and
    max across the slides/conditioning intervals as well as the coefficient of
    variation (``CV``) and standard deviation (``stdev``). The median value is the
    typically reported value. As the ``CV`` is (standard deviation / mean), it
    indicates the level of variability across the slides, with values closer to zero
    indicating lower variation.

    Confidence intervals are not computed by default. If ``num_resamples`` is
    given, the rows of ``X`` and ``Y`` are bootstrapped (resampled jointly, with
    replacement) and the analysis is repeated for every resample, as suggested
    in [2]. The half-width of the confidence interval of each statistic is then
    reported under the same name with a ``_conf`` suffix (e.g., ``median_conf``).


    Notes
    -----
    Compatible with:
        all samplers

    This implementation ignores all NaNs.

    When applied to grouped factors, the analysis is conducted on each factor
    individually, and the mean of their results are reported.


    Examples
    --------
        >>> X = latin.sample(problem, 1000)
        >>> Y = Ishigami.evaluate(X)
        >>> Si = pawn.analyze(problem, X, Y, S=10, print_to_console=False)


    Parameters
    ----------
    problem : dict
        The problem definition
    X : numpy.array
        A NumPy array containing the model inputs
    Y : numpy.array
        A NumPy array containing the model outputs
    S : int
        Number of slides; the conditioning intervals (default 10)
    print_to_console : bool
        Print results directly to console (default False)
    seed : int
        Seed value to ensure deterministic results
    num_resamples : int, optional
        The number of bootstrap resamples used to compute confidence intervals.
        No confidence intervals are computed if None (default None)
    conf_level : float
        The confidence interval level (default 0.95)


    References
    ----------
    1. Pianosi, F., Wagener, T., 2015.
           A simple and efficient method for global sensitivity analysis
           based on cumulative distribution functions.
           Environmental Modelling & Software 67, 1-11.
           https://doi.org/10.1016/j.envsoft.2015.01.004

    2. Pianosi, F., Wagener, T., 2018.
           Distribution-based sensitivity analysis from a generic input-output sample.
           Environmental Modelling & Software 108, 197-207.
           https://doi.org/10.1016/j.envsoft.2018.07.019

    3. Baroni, G., Francke, T., 2020.
           An effective strategy for combining variance- and
           distribution-based global sensitivity analysis.
           Environmental Modelling & Software, 134, 104851.
           https://doi.org/10.1016/j.envsoft.2020.104851

    4. Baroni, G., Francke, T., 2020.
           GSA-cvd
           Combining variance- and distribution-based global sensitivity analysis
           https://github.com/baronig/GSA-cvd
    """
    if seed is not None:
        np.random.seed(seed)

    if not 0 < conf_level < 1:
        raise RuntimeError("Confidence level must be between 0-1.")
    if num_resamples is not None and num_resamples < 2:
        raise ValueError("num_resamples must be at least 2.")

    D = problem["num_vars"]
    var_names, n_groups = extract_group_names(problem)

    results = np.full((D, 6), np.nan)
    temp_pawn = np.full((S, D), np.nan)

    step = 1 / S
    for d_i in range(D):
        seq = np.arange(0, 1 + step, step)
        X_di = X[:, d_i]
        X_q = np.nanquantile(X_di, seq)

        for s in range(S):
            if s == S - 1:
                # Include the maximum value in the final interval.
                Y_sel = Y[(X_di >= X_q[s]) & (X_di <= X_q[s + 1])]
            else:
                Y_sel = Y[(X_di >= X_q[s]) & (X_di < X_q[s + 1])]
            if len(Y_sel) == 0:
                # no available samples
                continue

            # KD value
            # Function returns a KS object which holds the KS statistic
            # and p-value
            # Note from scipy documentation:
            # if the K-S statistic is small or the p-value is high, then
            # we cannot reject the hypothesis that the distributions of
            # the two samples are the same.
            ks = ks_2samp(Y_sel, Y)
            temp_pawn[s, d_i] = ks.statistic

        p_ind = temp_pawn[:, d_i]
        mins = np.nanmin(p_ind)
        mean = np.nanmean(p_ind)
        med = np.nanmedian(p_ind)
        maxs = np.nanmax(p_ind)
        stdev = np.nanstd(p_ind)
        cv = np.nanstd(p_ind) / mean
        results[d_i, :] = [mins, mean, med, maxs, cv, stdev]

    groupings = None
    if n_groups < D:
        # Take the mean of effects from parameters that are grouped together
        groupings, _ = compute_groups_matrix(problem["groups"])
        results = _group_results(groupings, results)

    Si = ResultDict(
        [
            ("minimum", results[:, 0]),
            ("mean", results[:, 1]),
            ("median", results[:, 2]),
            ("maximum", results[:, 3]),
            ("CV", results[:, 4]),
            ("stdev", results[:, 5]),
        ]
    )

    if num_resamples is not None:
        rng = handle_seed(seed)
        N = Y.shape[0]
        resampled = np.full((num_resamples,) + results.shape, np.nan)
        for i in range(num_resamples):
            rows = rng.integers(N, size=N)
            res = _pawn_statistics(X[rows], Y[rows], S)
            if groupings is not None:
                res = _group_results(groupings, res)
            resampled[i] = res

        conf = norm.ppf(0.5 + conf_level / 2) * resampled.std(axis=0, ddof=1)
        for col, name in enumerate(list(Si.keys())):
            Si[f"{name}_conf"] = conf[:, col]

    Si["names"] = var_names

    if print_to_console:
        print(Si.to_df())

    return Si


def _group_results(groupings: np.ndarray, results: np.ndarray) -> np.ndarray:
    """Average each column of ``results`` across the members of every group."""
    return np.column_stack(
        [_group_metric(groupings, results[:, col]) for col in range(results.shape[1])]
    )


def _ks_statistics(
    labels: np.ndarray, S: int, order: np.ndarray, last: np.ndarray, cdf: np.ndarray
) -> np.ndarray:
    """Two-sample Kolmogorov-Smirnov statistic of every slice against all outputs.

    Equivalent to calling ``scipy.stats.ks_2samp(Y[labels == s], Y).statistic``
    for each slice ``s``, but all slices are handled in a single pass and no
    p-values are computed.

    As every conditional sample is a subset of ``Y``, both empirical CDFs are
    step functions which only change at the values of ``Y``. The largest
    distance between them is therefore attained at one of these values.

    Parameters
    ----------
    labels : np.ndarray
        Index of the slice each sample belongs to (-1 if it is in no slice)
    S : int
        Number of slices
    order : np.ndarray
        Indices which sort ``Y``
    last : np.ndarray
        Mask marking the last occurrence of each distinct value in sorted ``Y``
    cdf : np.ndarray
        Empirical CDF of ``Y``, evaluated at each of its distinct values

    Returns
    -------
    np.ndarray
        KS statistic for each slice (NaN for slices without any samples)
    """
    labels = labels[order]
    in_slice = np.flatnonzero(labels >= 0)

    member = np.zeros((labels.shape[0], S))
    member[in_slice, labels[in_slice]] = 1.0
    counts = member.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        cdf_cond = np.cumsum(member, axis=0)[last] / counts

    return np.abs(cdf_cond - cdf[:, None]).max(axis=0)


def _pawn_statistics(X: np.ndarray, Y: np.ndarray, S: int) -> np.ndarray:
    """Compute the PAWN summary statistics for every factor.

    Used for bootstrapping, where the analysis has to be repeated many times.

    Parameters
    ----------
    X : np.ndarray
        Model inputs
    Y : np.ndarray
        Model outputs
    S : int
        Number of slides; the conditioning intervals

    Returns
    -------
    np.ndarray
        Array of shape (D, 6) holding the minimum, mean, median, maximum, CV
        and standard deviation of the KS statistics across the slides
    """
    D = X.shape[1]
    results = np.full((D, 6), np.nan)
    if np.isnan(Y).any():
        # Distances to a distribution with missing values are undefined
        return results

    N = Y.shape[0]
    order = np.argsort(Y, kind="stable")
    Y_sorted = Y[order]
    last = np.append(Y_sorted[1:] != Y_sorted[:-1], True)
    cdf = (np.flatnonzero(last) + 1) / N

    step = 1 / S
    seq = np.arange(0, 1 + step, step)[: S + 1]
    for d_i in range(D):
        X_di = X[:, d_i]
        X_q = np.nanquantile(X_di, seq)

        # Slice `s` covers [X_q[s], X_q[s + 1]), with the last one also
        # including the maximum value.
        labels = np.searchsorted(X_q[1:-1], X_di, side="right")
        labels[np.isnan(X_di)] = -1

        p_ind = _ks_statistics(labels, S, order, last, cdf)
        if np.isnan(p_ind).all():
            continue

        mean = np.nanmean(p_ind)
        stdev = np.nanstd(p_ind)
        results[d_i, :] = [
            np.nanmin(p_ind),
            mean,
            np.nanmedian(p_ind),
            np.nanmax(p_ind),
            stdev / mean,
            stdev,
        ]

    return results


def cli_parse(parser):
    parser.add_argument(
        "-X", "--model-input-file", type=str, required=True, help="Model input file"
    )

    parser.add_argument(
        "-S",
        "--slices",
        type=int,
        required=False,
        default=10,
        help="Number of slices to take",
    )

    parser.add_argument(
        "-r",
        "--resamples",
        type=int,
        required=False,
        default=None,
        help="Number of bootstrap resamples for confidence intervals "
        "(default: no confidence intervals)",
    )
    return parser


def cli_action(args):
    problem = read_param_file(args.paramfile)
    X, Y = common_args.load_inputs(problem, args)
    analyze(
        problem,
        X,
        Y,
        S=args.slices,
        print_to_console=True,
        seed=args.seed,
        num_resamples=args.resamples,
    )


if __name__ == "__main__":
    common_args.run_cli(cli_parse, cli_action)
