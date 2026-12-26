from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import MultiSampleMethod
from ....test import MultiSampleTest


@dataclass(frozen=True)
class KruskalWallis(MultiSampleTest, method=MultiSampleMethod.KRUSKAL_WALLIS):
    """
    Kruskal-Wallis H test of whether several samples come from one distribution.

    The nonparametric counterpart of one-way analysis of variance, sensitive mainly
    to differences in location. Undefined when all observations are equal.
    """

    min_samples = 1

    @override
    def _is_defined(self, samples: list[Float64Array]) -> bool:
        return bool(np.ptp(np.concatenate(samples)) > 0)

    @override
    def _compute(self, samples: list[Float64Array]) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(
            stats.kruskal(*samples), degrees_of_freedom=len(samples) - 1
        )
