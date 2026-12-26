from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import MultiSampleMethod
from ....test import MultiSampleTest


@dataclass(frozen=True)
class Friedman(MultiSampleTest, method=MultiSampleMethod.FRIEDMAN):
    """
    Friedman test of whether repeated measures of the same subjects come from one distribution.

    The nonparametric counterpart of repeated-measures analysis of variance. It
    ranks the observations within each subject, so it takes at least three
    measurements per subject. Undefined when every subject has equal measurements.
    """

    min_groups = 3
    is_repeated_measures = True

    @override
    def _is_defined(self, samples: list[Float64Array]) -> bool:
        return bool(np.any(np.ptp(np.column_stack(samples), axis=1) > 0))

    @override
    def _compute(self, samples: list[Float64Array]) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(
            stats.friedmanchisquare(*samples), degrees_of_freedom=len(samples) - 1
        )
