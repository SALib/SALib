from typing import Dict, Optional
import numpy as np
from scipy.stats import norm

from . import common_args
from ..util import (
    read_param_file,
    ResultDict,
    extract_group_names,
    compute_groups_matrix,
    _group_metric,
)

__all__ = ["analyze"]


def analyze(
    problem: Dict,
    X: np.array,
    Y: np.array,
    sample_sets: int,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    print_to_console: bool = False,
    seed: Optional[int] = None,
) -> Dict:
    """Radial Elementary Effects Analysis.

    Calculates `mu`, `mu_star`, `sigma` and `mu_star_conf` as with Morris OAT.

    - ``mu`` metric indicates the mean of the distribution
    - ``mu_star`` metric indicates the mean of the distribution of absolute values
    - ``sigma`` is the standard deviation of the distribution

    When applied to grouped factors, the analysis is conducted on each factor
    individually, and the average of the group members is reported.
    Confidence intervals are also averaged, which may understate the true
    uncertainty of the group-level estimate.
    Following the Morris method, ``sigma`` is only reported for groups with a
    single member and set to ``NaN`` otherwise.

    Notes
    -----
    Compatible with:
        - :func:`SALib.sample.radial.radial_sobol.sample`
        - :func:`SALib.sample.radial.radial_mc.sample`

    References
    ----------
    .. [1] Campolongo, F., Saltelli, A., Cariboni, J., 2011.
           From screening to quantitative sensitivity analysis: A unified approach.
           Computer Physics Communications 182, 978–988.
           https://www.sciencedirect.com/science/article/pii/S0010465510005321
           DOI: 10.1016/j.cpc.2010.12.039

    .. [2] Campolongo, F., Cariboni, J., Saltelli, A., 2007.
           An effective screening design for sensitivity analysis of large models.
           Environmental Modelling & Software 22, 1509–1518.
           https://doi.org/10.1016/j.envsoft.2006.10.004

    Parameters
    ----------
    problem : dict
        The SALib problem specification

    X : np.array
        An array containing the model inputs of dtype=float

    Y : np.array
        An array containing the model outputs of dtype=float

    sample_sets : int
        The number of sample sets used to create result set `Y`

    num_resamples : int
        The number of resamples to calculate `mu_star_conf` (default 100)

    conf_level : float
        The confidence interval level (default 0.95)

    print_to_console : bool
        Print results directly to console (default False)

    seed : int
        Seed value to use for np.random.seed

    Returns
    --------
    Si : dict
    """
    num_vars = problem["num_vars"]

    # Each `n`th item from 0-position is the baseline for
    # that N group.
    nth = num_vars + 1

    assert (
        X.shape[0] == Y.shape[0]
    ), "X and Y must be of corresponding size (number of X values must match number of Y values)"

    assert (
        X.shape[0] / sample_sets
    ) == nth, "Number of parameter set groups must match number of parameters + 1"

    assert (
        Y.shape[0] / sample_sets
    ) == nth, "Number of result set groups must match number of parameters + 1"

    if seed is not None:
        np.random.seed(seed)

    ee = np.full((sample_sets, num_vars), np.nan)

    X_base = X[0::nth]
    Y_base = Y[0::nth]
    for i in range(num_vars):
        pos = i + 1

        # Collect every `n`th element
        # which is the perturbation point
        x_tmp = X_base[:, i] - X[pos::nth, i]

        # A perturbation point can coincide with the baseline in the perturbed
        # coordinate (Sobol' sequences repeat values). Its elementary effect is
        # undefined (0/0), so it is left as NaN and excluded from the
        # statistics rather than counted as a zero effect.
        step = x_tmp != 0
        ee[step, i] = (Y_base[step] - Y[pos::nth][step]) / x_tmp[step]
    # End for

    group_names, _ = extract_group_names(problem)

    Si = ResultDict(
        (k, [None] * len(group_names)) for k in ["names", "mu", "mu_star", "sigma"]
    )

    mu = np.nanmean(ee, axis=0)
    mu_star = np.nanmean(np.abs(ee), axis=0)
    mu_star_conf = compute_radial_ee_confidence(
        ee, sample_sets, num_resamples, conf_level
    )
    sigma = np.nanstd(ee, ddof=1, axis=0)

    if len(group_names) < num_vars:
        groupings, _ = compute_groups_matrix(problem["groups"])

        Si["mu"] = _group_metric(groupings, mu)
        Si["mu_star"] = _group_metric(groupings, mu_star)
        Si["mu_star_conf"] = _group_metric(groupings, mu_star_conf)

        # Morris convention: sigma is meaningless for multi-member groups
        sigma_agg = _group_metric(groupings, sigma)
        grouped_sigma = np.full(len(group_names), np.nan, dtype=float)
        np.copyto(grouped_sigma, sigma_agg, where=groupings.sum(axis=0) == 1)
        Si["sigma"] = grouped_sigma
    else:
        Si["mu"] = mu
        Si["mu_star"] = mu_star
        Si["mu_star_conf"] = mu_star_conf
        Si["sigma"] = sigma

    Si["names"] = group_names

    if print_to_console:
        print(Si.to_df())

    return Si


def compute_radial_ee_confidence(
    ee: np.array, N: int, num_resamples: int, conf_level: float = 0.95
) -> np.array:
    """Uses bootstrapping where the elementary effects are resampled with
    replacement to produce a histogram of resampled mu_star metrics.
    This resample is used to produce a confidence interval.

    Based on, and largely identical to, `morris.compute_mu_star_confidence`.

    Arguments
    ---------
    si : np.array
        The sensitivity effect for each parameter

    N : int
        The number of sample sets used

    num_resamples : int
        The number of resamples to calculate `mu_star_conf` (default 1000)

    conf_level : float
        The confidence interval level (default 0.95)

    Returns
    ---------
    conf : np.array
        Confidence bounds for mu_star for each parameter
    """
    if not 0 < conf_level < 1:
        raise ValueError("Confidence level must be between 0-1.")

    resample_index = np.random.randint(ee.shape[0], size=(num_resamples, N))
    ee_resampled = ee[resample_index]

    # Compute average of the absolute values over each of the resamples
    mu_star_resampled = np.nanmean(np.abs(ee_resampled), axis=1)

    return norm.ppf(0.5 + conf_level / 2.0) * mu_star_resampled.std(ddof=1, axis=0)


def cli_parse(parser):
    parser.add_argument(
        "-X",
        "--model-input-file",
        type=str,
        required=True,
        default=None,
        help="Model input file",
    )
    parser.add_argument(
        "-n",
        "--sample_sets",
        type=int,
        required=True,
        help="Number of sample sets used",
    )
    parser.add_argument(
        "-r",
        "--resamples",
        type=int,
        required=False,
        default=1000,
        help="Number of bootstrap resamples for \
                              confidence intervals",
    )
    parser.add_argument(
        "-L",
        "--conf_level",
        type=float,
        required=False,
        default=0.95,
        help="The confidence interval level (default: 0.95)",
    )
    return parser


def cli_action(args):
    problem = read_param_file(args.paramfile)

    X, Y = common_args.load_inputs(problem, args)
    num_samples = args.sample_sets

    analyze(
        problem,
        X,
        Y,
        num_samples,
        num_resamples=args.resamples,
        conf_level=args.conf_level,
        print_to_console=True,
        seed=args.seed,
    )


if __name__ == "__main__":
    common_args.run_cli(cli_parse, cli_action)
