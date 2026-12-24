"""A set of utility functions"""

from typing import Dict, Tuple

import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import scipy as sp  # type: ignore
from typing import List

from .util_funcs import (  # noqa: F401, E402
    avail_approaches,
    read_param_file,
    _check_bounds,
    _check_groups,
    handle_seed,
)  # noqa: F401, E402
from .problem import ProblemSpec  # noqa: F401, E402
from .results import ResultDict  # noqa: F401, E402


__all__ = ["scale_samples", "read_param_file", "avail_approaches", "handle_seed"]


def _scale_samples(params: np.ndarray, bounds: List):
    """Rescale samples in 0-to-1 range to arbitrary bounds

    Parameters
    ----------
    params : numpy.ndarray
        numpy array of dimensions `num_params`-by-:math:`N`,
        where :math:`N` is the number of samples

    bounds : list
        list of lists of dimensions `num_params`-by-2
    """
    # Check bounds are legal (upper bound is greater than lower bound)
    lower_bounds, upper_bounds = _check_bounds(bounds)

    if np.any(lower_bounds >= upper_bounds):
        raise ValueError(
            "Bounds are not legal (upper bound must be greater than lower bound)"
        )

    # This scales the samples in-place, by using the optional output
    # argument for the numpy ufunctions
    # The calculation is equivalent to:
    #   sample * (upper_bound - lower_bound) + lower_bound
    np.add(
        np.multiply(params, (upper_bounds - lower_bounds), out=params),
        lower_bounds,
        out=params,
    )


def scale_samples(params: np.ndarray, problem: Dict):
    """Scale samples based on specified distribution (defaulting to uniform).

    Adds an entry to the problem specification to indicate samples have been
    scaled to maintain backwards compatibility (`sample_scaled`).

    Parameters
    ----------
    params : np.ndarray,
        numpy array of dimensions `num_params`-by-:math:`N`,
        where :math:`N` is the number of samples
    problem : dictionary,
        SALib problem specification

    Returns
    -------
    np.ndarray, scaled samples
    """
    bounds = problem["bounds"]
    dists = problem.get("dists")

    if dists is None:
        _scale_samples(params, bounds)
    else:
        if params.shape[1] != len(dists):
            msg = "Mismatch in number of parameters and distributions.\n"
            msg += "Num parameters: {}".format(params.shape[1])
            msg += "Num distributions: {}".format(len(dists))
            raise ValueError(msg)

        params = _nonuniform_scale_samples(params, bounds, dists)

    problem["sample_scaled"] = True

    return params
    # limited_params = limit_samples(params, upper_bound, lower_bound, dists)


def _unscale_samples(params, bounds):
    """Rescale samples from arbitrary bounds back to [0,1] range

    Parameters
    ----------
    bounds : list
        list of lists of dimensions num_params-by-2
    params : numpy.ndarray
        numpy array of dimensions num_params-by-N,
        where N is the number of samples
    """
    # Check bounds are legal (upper bound is greater than lower bound)
    b = np.array(bounds)
    lower_bounds = b[:, 0]
    upper_bounds = b[:, 1]

    if np.any(lower_bounds >= upper_bounds):
        raise ValueError(
            "Bounds are not legal (upper bound must be greater than lower bound)"
        )

    # This scales the samples in-place, by using the optional output
    # argument for the numpy ufunctions
    # The calculation is equivalent to:
    #   (sample - lower_bound) / (upper_bound - lower_bound)
    np.divide(
        np.subtract(params, lower_bounds, out=params),
        np.subtract(upper_bounds, lower_bounds),
        out=params,
    )


def _nonuniform_scale_samples(params, bounds, dists):
    """Rescale samples in 0-to-1 range to other distributions

    Parameters
    ----------
    params : numpy.ndarray
        numpy array of dimensions num_params-by-N,
        where N is the number of samples
    dists : list
        list of distributions, one for each parameter
            unif: uniform with lower and upper bounds
            logunif: logarithmic uniform with lower and upper bounds
            triang: triangular with lower and upper bounds, as well as
                    location of peak
                    The location of peak is in percentage of width
                    e.g. :code:`[1.0, 3.0, 0.5]` indicates 1.0 to 3.0 with a
                    peak at 2.0
            norm: normal distribution with mean and standard deviation
            truncnorm: truncated normal distribution with lower and upper
                    bounds, mean and standard deviation
            lognorm: lognormal with ln-space mean and standard deviation
            weibull: weibull distribution with shape, scale and optional location
    """
    b = np.array(bounds, dtype=object)

    # initializing matrix for converted values
    conv_params = np.empty_like(params)

    # loop over the parameters
    for i in range(conv_params.shape[1]):
        # setting first and second arguments for distributions
        b1 = b[i][0]  # ending
        b2 = b[i][1]  # 0-1

        if dists[i] == "triang":
            if len(b[i]) == 3:
                loc_start = b[i][0]  # loc start
                b1 = b[i][1]  # triangular distribution end
                b2 = b[i][2]  # 0-1 aka c (the peak)
            else:
                raise ValueError(
                    "Unknown triangular distribution specification. Check"
                    " problem specification."
                )

            # checking for correct parameters
            if b1 <= loc_start or not 0 <= b2 <= 1:
                raise ValueError(
                    """Triangular distribution bound error: Scale must be
                    greater than zero; peak on interval [0,1], triangular
                    start value must be smaller than end value"""
                )
            else:
                conv_params[:, i] = sp.stats.triang.ppf(
                    params[:, i], c=b2, scale=b1 - loc_start, loc=loc_start
                )

        elif dists[i] == "unif":
            if b1 >= b2:
                raise ValueError(
                    """Uniform distribution: lower bound
                    must be less than upper bound"""
                )
            else:
                conv_params[:, i] = params[:, i] * (b2 - b1) + b1

        elif dists[i] == "logunif":
            if b1 <= 0 or b2 <= 0:
                raise ValueError("Log-uniform distribution: both bounds must be > 0")
            if b1 >= b2:
                raise ValueError(
                    "Log-uniform distribution: lower bound must be less than upper bound"
                )
            conv_params[:, i] = sp.stats.loguniform.ppf(params[:, i], a=b1, b=b2)

        elif dists[i] == "norm":
            if b2 <= 0:
                raise ValueError("""Normal distribution: stdev must be > 0""")
            else:
                conv_params[:, i] = sp.stats.norm.ppf(params[:, i], loc=b1, scale=b2)

        # Truncated normal distribution
        # parameters are lower bound and upper bound, mean and stdev
        elif dists[i] == "truncnorm":
            b3 = b[i][2]
            b4 = b[i][3]
            if b4 <= 0:
                raise ValueError(
                    """Truncated normal distribution: stdev must
                    be > 0"""
                )
            if b1 >= b2:
                raise ValueError(
                    """Truncated normal distribution: lower bound
                    must be less than upper bound"""
                )
            else:
                conv_params[:, i] = sp.stats.truncnorm.ppf(
                    params[:, i], (b1 - b3) / b4, (b2 - b3) / b4, loc=b3, scale=b4
                )

        # lognormal distribution (ln-space, not base-10)
        # parameters are ln-space mean and standard deviation
        elif dists[i] == "lognorm":
            # checking for valid parameters
            if b2 <= 0:
                raise ValueError("""Lognormal distribution: stdev must be > 0""")
            else:
                conv_params[:, i] = np.exp(
                    sp.stats.norm.ppf(params[:, i], loc=b1, scale=b2)
                )

        # Weibull distribution
        # parameters are shape (k), scale (lambda) and optional location
        elif dists[i] == "weibull":
            # checking for location parameter
            if len(b[i]) == 3:
                b1 = b[i][0]  # shape (k)
                b2 = b[i][1]  # scale (lambda)
                loc_start = b[i][2]  # location
            elif len(b[i]) == 2:
                b1 = b[i][0]
                b2 = b[i][1]
                loc_start = 0
            else:
                raise ValueError(
                    "Unknown Weibull distribution specification. Check"
                    " problem specification."
                )

            if b1 <= 0 or b2 <= 0:
                raise ValueError(
                    """Weibull distribution: shape and scale must be > 0"""
                )
            else:
                conv_params[:, i] = sp.stats.weibull_min.ppf(
                    params[:, i], c=b1, scale=b2, loc=loc_start
                )

        else:
            valid_dists = [
                "unif",
                "triang",
                "norm",
                "truncnorm",
                "lognorm",
                "logunif",
                "weibull",
            ]
            raise ValueError("Distributions: choose one of %s" % ", ".join(valid_dists))

    return conv_params


def _nonuniform_unscale_samples(params, bounds, dists):
    """Map samples back to the 0-to-1 range with the CDF of their distribution

    The inverse of :func:`_nonuniform_scale_samples`, which documents the
    meaning of ``bounds`` for each distribution.

    Parameters
    ----------
    params : numpy.ndarray
        numpy array of dimensions N-by-num_params,
        where N is the number of samples
    bounds : list
        list of distribution parameters, one entry for each parameter
    dists : list
        list of distributions, one for each parameter

    Returns
    -------
    np.ndarray, samples in the 0-to-1 range
    """
    unscaled = np.empty(params.shape, dtype=float)
    for i, (b, dist) in enumerate(zip(bounds, dists)):
        x = params[:, i]
        if dist == "unif":
            unscaled[:, i] = (x - b[0]) / (b[1] - b[0])
        elif dist == "logunif":
            unscaled[:, i] = sp.stats.loguniform.cdf(x, a=b[0], b=b[1])
        elif dist == "triang":
            unscaled[:, i] = sp.stats.triang.cdf(x, c=b[2], loc=b[0], scale=b[1] - b[0])
        elif dist == "norm":
            unscaled[:, i] = sp.stats.norm.cdf(x, loc=b[0], scale=b[1])
        elif dist == "truncnorm":
            lower, upper, mean, stdev = b
            unscaled[:, i] = sp.stats.truncnorm.cdf(
                x, (lower - mean) / stdev, (upper - mean) / stdev, loc=mean, scale=stdev
            )
        elif dist == "lognorm":
            unscaled[:, i] = sp.stats.lognorm.cdf(x, s=b[1], scale=np.exp(b[0]))
        elif dist == "weibull":
            loc = b[2] if len(b) == 3 else 0
            unscaled[:, i] = sp.stats.weibull_min.cdf(x, c=b[0], scale=b[1], loc=loc)
        else:
            raise ValueError(f"Unknown distribution: {dist}")

    return unscaled


def extract_group_names(p: Dict) -> Tuple:
    """Get a unique set of the group names.

    Maintains specified order of group names.
    `groups` should be a list of parameter names if groups are not defined.

    Parameters
    ----------
    p : ProblemSpec or Dict

    Returns
    -------
    tuple : names, number of groups
    """
    if "groups" not in p or not p["groups"]:
        groups = p["names"]
    else:
        groups = p["groups"]

    names = list(pd.unique(np.array(groups)))
    number = len(names)

    return names, number


def compute_groups_matrix(groups: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Generate matrix which notes factor membership of groups

    Computes a k-by-g matrix which notes factor membership of groups
    where:
        k is the number of variables (factors)
        g is the number of groups
    Also returns a g-length list of unique group_names whose positions
    correspond to the order of groups in the k-by-g matrix

    Parameters
    ----------
    groups : List
        Group names corresponding to each variable

    Returns
    -------
    tuple
        containing group matrix assigning parameters to
        groups and a list of unique group names
    """
    num_vars = len(groups)
    unique_group_names = list(pd.unique(np.array(groups)))
    number_of_groups = len(unique_group_names)

    indices = dict([(x, i) for (i, x) in enumerate(unique_group_names)])

    output = np.zeros((num_vars, number_of_groups), dtype=int)

    for parameter_row, group_membership in enumerate(groups):
        group_index = indices[group_membership]
        output[parameter_row, group_index] = 1

    return output, unique_group_names


def _group_metric(groups: np.ndarray, ungrouped_metric: np.ndarray) -> np.ndarray:
    """Compute the mean value of a metric across group members.

    Parameters
    ----------
    groups : np.ndarray
        Group membership matrix (num_vars x num_groups), as returned by
        :func:`compute_groups_matrix`
    ungrouped_metric : np.ndarray
        Metric calculated for each variable (i.e., without groups)

    Returns
    -------
    metric : np.ndarray
        Mean value of the metric for each group

    Notes
    -----
    Note that metrics which are averaged (rather than averaged by their
    absolute value, like Morris' ``mu_star``) can exhibit cancellation
    effects: a group containing one parameter with a strong positive effect
    and another with a strong negative effect may appear to have a
    negligible effect overall.

    Confidence intervals (``*_conf`` metrics) are averaged across group
    members rather than recomputed from the resampling distribution. The
    averaged value is indicative only and understates the true uncertainty
    of the group-level statistic.
    """
    groups = np.array(groups, dtype=bool)

    masked = np.ma.masked_array(ungrouped_metric * groups.T, mask=(groups ^ 1).T)
    metric = np.ma.mean(masked, axis=1)

    return metric


def _define_problem_with_groups(problem: Dict) -> Dict:
    """
    Checks if the user defined the 'groups' key in the problem dictionary.
    If not, makes the 'groups' key equal to the variables names. In other
    words, the number of groups will be equal to the number of variables, which
    is equivalent to no groups.

    Parameters
    ----------
    problem : dict
        The problem definition

    Returns
    -------
    problem : dict
        The problem definition with the 'groups' key, even if the user doesn't
        define it
    """
    # Checks if there isn't a key 'groups' or if it exists and is set to 'None'
    if "groups" not in problem or not problem["groups"]:
        problem["groups"] = problem["names"]
    elif len(problem["groups"]) != problem["num_vars"]:
        raise ValueError(
            "Number of entries in 'groups' should be the same " "as in 'names'"
        )
    return problem


def _compute_delta(num_levels: int) -> float:
    """Computes the delta value from number of levels

    Parameters
    ---------
    num_levels : int
        The number of levels

    Returns
    -------
    float
    """
    return num_levels / (2.0 * (num_levels - 1))
