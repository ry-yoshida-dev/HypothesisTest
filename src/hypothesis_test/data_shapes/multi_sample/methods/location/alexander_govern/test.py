from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import MultiSampleMethod
from ....test import MultiSampleTest


@dataclass(frozen=True)
class AlexanderGovern(MultiSampleTest, method=MultiSampleMethod.ALEXANDER_GOVERN):
    """
    Alexander-Govern test of whether several population means are equal.

    Like Welch's F-test, it allows unequal variances, and it keeps its size better
    when the variances and sample sizes are unbalanced. Assumes normally distributed
    observations. Undefined when any sample is constant.
    """

    @override
    def _is_defined(self, samples: list[Float64Array]) -> bool:
        return all(np.ptp(sample) > 0 for sample in samples)

    @override
    def _compute(self, samples: list[Float64Array]) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(
            stats.alexandergovern(*samples), degrees_of_freedom=len(samples) - 1
        )
