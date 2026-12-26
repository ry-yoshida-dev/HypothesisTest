from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ......alternative import Alternative
from ......results import HypothesisTestResult
from ....method import OneSampleMethod
from ....test import OneSampleTest


@dataclass(frozen=True)
class Sign(OneSampleTest, method=OneSampleMethod.SIGN):
    """
    Sign test of whether the population median equals a value.

    Makes no assumption about the shape of the distribution, at the cost of power.
    Observations equal to the hypothesized median are dropped. The statistic is the
    number of observations above the hypothesized median.

    Attributes
    ----------
    population_median : float
        The population median under the null hypothesis.
    alternative : Alternative
        Alternative hypothesis about the population median.
    """

    population_median: float = 0.0
    alternative: Alternative = Alternative.TWO_SIDED

    min_samples = 1

    def __post_init__(self) -> None:
        ParameterValidator.require_finite_numbers(population_median=self.population_median)
        ParameterValidator.require_instances(Alternative, alternative=self.alternative)

    @override
    def _is_defined(self, sample: Float64Array) -> bool:
        return bool(np.any(sample != self.population_median))

    @override
    def _compute(self, sample: Float64Array) -> HypothesisTestResult:
        num_above: int = int(np.count_nonzero(sample > self.population_median))
        num_below: int = int(np.count_nonzero(sample < self.population_median))
        outcome = stats.binomtest(
            num_above, num_above + num_below, alternative=self.alternative.option_name
        )
        return HypothesisTestResult(statistic=float(num_above), p_value=float(outcome.pvalue))
