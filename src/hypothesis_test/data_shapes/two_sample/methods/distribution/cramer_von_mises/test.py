from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from scipy import stats

from ......results import HypothesisTestResult
from ....method import TwoSampleMethod
from ....test import TwoSampleTest


@dataclass(frozen=True)
class CramerVonMises(TwoSampleTest, method=TwoSampleMethod.CRAMER_VON_MISES):
    """
    Two-sample Cramér-von Mises test of whether two samples come from one distribution.

    Detects any difference between the distributions from the squared distances of
    their empirical distribution functions summed over all observations, which
    makes it more powerful than the Kolmogorov-Smirnov test against many
    alternatives.
    """

    @override
    def _compute(self, first: Float64Array, second: Float64Array) -> HypothesisTestResult:
        return HypothesisTestResult.from_outcome(stats.cramervonmises_2samp(first, second))
