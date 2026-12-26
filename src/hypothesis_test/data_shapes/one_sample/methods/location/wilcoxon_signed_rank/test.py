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
class WilcoxonSignedRank(OneSampleTest, method=OneSampleMethod.WILCOXON_SIGNED_RANK):
    """
    Wilcoxon signed-rank test of whether a symmetric distribution is centered at a value.

    The nonparametric counterpart of the one-sample and paired t-tests. Observations
    equal to the hypothesized median are dropped. The statistic is the smaller of
    the signed-rank sums for a two-sided alternative, and the sum of the ranks of
    positive deviations otherwise.

    Attributes
    ----------
    population_median : float
        The center of the distribution under the null hypothesis.
    alternative : Alternative
        Alternative hypothesis about the center.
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
        return HypothesisTestResult.from_outcome(
            stats.wilcoxon(
                sample - self.population_median, alternative=self.alternative.option_name
            )
        )
