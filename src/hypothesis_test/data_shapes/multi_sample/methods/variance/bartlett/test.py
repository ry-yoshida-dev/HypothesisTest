from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import MultiSampleMethod
from ....test import MultiSampleTest


@dataclass(frozen=True)
class Bartlett(MultiSampleTest, method=MultiSampleMethod.BARTLETT):
    """
    Bartlett's test of whether several normal populations have equal variances.

    More powerful than Levene's test for normal data, but sensitive to departures
    from normality. Undefined when any sample is constant.
    """

    @override
    def _is_defined(self, samples: list[Float64Array]) -> bool:
        return all(np.ptp(sample) > 0 for sample in samples)

    @override
    def _compute(self, samples: list[Float64Array]) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(
            stats.bartlett(*samples), degrees_of_freedom=len(samples) - 1
        )
