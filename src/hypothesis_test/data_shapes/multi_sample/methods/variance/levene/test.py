from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from scipy import stats

from ......options import Center
from ......results import HypothesisTestResult
from ......validation import ParameterValidator
from ....method import MultiSampleMethod
from ....test import MultiSampleTest


@dataclass(frozen=True)
class Levene(MultiSampleTest, method=MultiSampleMethod.LEVENE):
    """
    Levene's test of whether several populations have equal variances.

    An F-test on the absolute deviations from each group's center, robust to
    departures from normality with the median as the center. Undefined when the
    deviations within every sample are equal, as they are for samples of two
    observations.

    Attributes
    ----------
    center : Center
        Center from which deviations are measured.
    """

    center: Center = Center.MEDIAN

    def __post_init__(self) -> None:
        ParameterValidator.require_members(Center, center=self.center)

    @override
    def _is_defined(self, samples: list[Float64Array]) -> bool:
        # The F-test divides by the spread of the deviations within the samples, so
        # equal deviations make the statistic infinite rather than significant.
        return any(np.ptp(np.abs(sample - self.center.locate(sample))) > 0 for sample in samples)

    @override
    def _compute(self, samples: list[Float64Array]) -> HypothesisTestResult:
        num_observations: int = sum(sample.size for sample in samples)
        return HypothesisTestResult.from_outcome(
            stats.levene(*samples, center=self.center.option_name),
            degrees_of_freedom=len(samples) - 1,
            denominator_degrees_of_freedom=num_observations - len(samples),
        )
