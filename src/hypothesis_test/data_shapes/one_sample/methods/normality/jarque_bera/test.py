from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import OneSampleMethod
from ....test import OneSampleTest


@dataclass(frozen=True)
class JarqueBera(OneSampleTest, method=OneSampleMethod.JARQUE_BERA):
    """
    Jarque-Bera test of whether a sample comes from a normal distribution.

    Compares the sample skewness and kurtosis with those of a normal distribution
    through their asymptotic chi-square distribution with two degrees of freedom,
    so it suits large samples.
    """

    @override
    def _is_defined(self, sample: Float64Array) -> bool:
        return bool(np.ptp(sample) > 0)

    @override
    def _compute(self, sample: Float64Array) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(stats.jarque_bera(sample), degrees_of_freedom=2)
