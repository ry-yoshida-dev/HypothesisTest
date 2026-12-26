from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import OneSampleMethod
from ....test import OneSampleTest


@dataclass(frozen=True)
class DAgostinoPearson(OneSampleTest, method=OneSampleMethod.DAGOSTINO_PEARSON):
    """
    D'Agostino-Pearson omnibus test of whether a sample comes from a normal distribution.

    Combines tests of skewness and kurtosis into a chi-square statistic with two
    degrees of freedom. Its kurtosis test needs at least 20 observations.
    """

    min_samples = 20

    @override
    def _is_defined(self, sample: Float64Array) -> bool:
        return bool(np.ptp(sample) > 0)

    @override
    def _compute(self, sample: Float64Array) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(stats.normaltest(sample), degrees_of_freedom=2)
