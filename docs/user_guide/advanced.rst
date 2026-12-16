==================
Advanced Examples
==================

Group sampling
~~~~~~~~~~~~~~
It is sometimes useful to perform sensitivity analysis on groups of input variables to reduce the number of model runs required, when variables belong to the same component of a model, or there is some reason to believe that they should behave similarly.

The following samplers take group definitions into account when generating samples:

* :func:`SALib.sample.sobol.sample` (Sobol' / Saltelli sampling)
* :func:`SALib.sample.morris.sample` (Morris sampling)
* :func:`SALib.sample.latin.sample` (Latin Hypercube sampling)

Group definitions are also used by the analysis methods to report results per
group: when a ``groups`` entry is defined, the analyses for
``delta``, ``dgsm``, ``discrepancy``, ``fast``, ``morris``, ``pawn``,
``radial_ee``, ``rbd_fast``, ``rsa``, and ``sobol`` conduct the analysis on
each factor individually and report the average of the group members.
The ``shapley`` analysis also reports per group, but sums the members'
contributions instead of averaging them, since Shapley values combine over
a group by summation. The ``ff``, ``hdmr``, and ``enhanced_hdmr`` methods do
not support groups: they warn that the group definitions are ignored and
report results for each factor individually.

For ``morris``, ``sigma`` is only reported for groups with a single parameter
and is set to ``NaN`` for multi-member groups (``radial_ee`` follows this same
convention). In grouped Morris sampling, all parameters in a group are
perturbed simultaneously with independent ``+delta`` or ``-delta`` step signs,
so co-perturbed members can reinforce or cancel across trajectories and leave
grouped ``mu`` and ``sigma`` undefined. Returning ``NaN`` prevents plotting and
interpretation from treating an undefined value as zero interaction. Use
``mu_star`` when screening multi-member groups.

Groups can be specified in two ways.

First, as a fourth column in the parameter file:

.. code:: python

    # name lower_bound upper_bound group_name
    P1 0.0 1.0 Group_1
    P2 0.0 5.0 Group_2
    P3 0.0 5.0 Group_2
    ...etc.

Or, as an additional key in the :code:`problem` dictionary:

.. code:: python

    problem = {
        'groups': ['Group_1', 'Group_2', 'Group_2'],
        'names': ['x1', 'x2', 'x3'],
        'num_vars': 3,
        'bounds': [[-3.14, 3.14], [-3.14, 3.14], [-3.14, 3.14]]
    }

:code:`groups` is a list of strings specifying the group name of each variable.
The rest of the code stays the same:

.. code:: python

    param_values = saltelli.sample(problem, 1024)
    Y = Ishigami.evaluate(param_values)
    Si = sobol.analyze(problem, Y, print_to_console=True)


But the output is printed by group:

::

                ST   ST_conf
    Group_1  0.555309  0.084058
    Group_2  0.684332  0.057449
                S1   S1_conf
    Group_1  0.316696  0.056797
    Group_2  0.456497  0.079049
                            S2   S2_conf
    (Group_1, Group_2)  0.238909  0.127195

    |            ST   ST_conf
    | Group_1  0.555309  0.084058
    | Group_2  0.684332  0.057449
    |             S1   S1_conf
    | Group_1  0.316696  0.056797
    | Group_2  0.456497  0.079049
    |                         S2   S2_conf
    | (Group_1, Group_2)  0.238909  0.127195


The output can then be converted to a Pandas DataFrame for further analysis.

.. code:: python

    total_Si, first_Si, second_Si = Si.to_df()


Generating alternate distributions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In :ref:`basics`, we generated a uniform sample of parameter space.

.. code:: python

    from SALib.sample import saltelli
    from SALib.analyze import sobol
    from SALib.test_functions import Ishigami
    import numpy as np

    problem = {
        'num_vars': 3,
        'names': ['x1', 'x2', 'x3'],
        'bounds': [[-3.14159265359, 3.14159265359],
                   [-3.14159265359, 3.14159265359],
                   [-3.14159265359, 3.14159265359]]
    }

    param_values = saltelli.sample(problem, 1024)

SALib is also capable of generating alternate sampling distributions by
specifying a :code:`dists` entry in the :code:`problem` specification.

As implied in the basic example, a uniform distribution is the default.

Each :code:`bounds` row supplies the parameters for its corresponding
:code:`dists` entry. Uniform and log-uniform rows contain lower and upper
bounds. Triangular and truncated normal rows also contain bounds, followed
by additional distribution parameters. A normal row contains a mean and
standard deviation.

:code:`bounds` definitions for available distributions:

* unif: uniform distribution
    e.g. :code:`[-np.pi, np.pi]` defines the lower and upper bounds
* logunif: logarithmic uniform with lower and upper bounds
* triang: triangular with lower and upper bounds, as well as
     location of peak
     The peak location is a fraction from 0 to 1 of the interval width.
     e.g. :code:`[1.0, 3.0, 0.5]` indicates 1.0 to 3.0 with a peak at 2.0
* norm: normal distribution with mean and standard deviation
* truncnorm: truncated normal distribution with lower and upper bounds, mean and standard deviation
    e.g. :code:`[-3, 3, 0, 1]` indicates a lower bound of -3,
    upper bound of 3, mean 0 and standard deviation of 1.
* lognorm: lognormal with ln-space mean and standard deviation
* weibull: weibull distribution with shape, scale, and optional location parameters.
    e.g. :code:`[1.5, 1.0, 5.0]` indicates a shape (k) of 1.5, scale (lambda) of 1.0, and a location of 5.0.
    If only two values are provided, the location is assumed to be 0.
    e.g. :code:`[1.5, 1.0]` assumes a location of 0.


For three independent standard normal inputs, set each mean to 0 and each
standard deviation to 1.

.. code:: python

    from SALib.sample import sobol

    problem = {
        'num_vars': 3,
        'names': ['x1', 'x2', 'x3'],
        'bounds': [[0, 1], [0, 1], [0, 1]],
        'dists': ['norm', 'norm', 'norm'],
    }
    param_values = sobol.sample(problem, 1024, seed=42)

A problem can also mix distributions.

.. code:: python

    problem = {
        'names': ['x1', 'x2', 'x3'],
        'num_vars': 3,
        'bounds': [[-np.pi, np.pi], [1.0, 0.2], [0.0, 3, 0.5]],
        'groups': ['G1', 'G2', 'G1'],
        'dists': ['unif', 'lognorm', 'triang']
    }
