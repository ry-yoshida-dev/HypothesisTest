from dataclasses import dataclass
from typing import override

from array_type import Float64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ......alternative import Alternative
from ......results import HypothesisTestResult
from ....method import TwoSampleMethod
from ....test import TwoSampleTest


@dataclass(frozen=True)
class KolmogorovSmirnov(TwoSampleTest, method=TwoSampleMethod.KOLMOGOROV_SMIRNOV):
    """
    Two-sample Kolmogorov-Smirnov test of whether two samples come from one distribution.

    Detects any difference between the distributions, and is most sensitive near
    their medians. The statistic is the largest distance between the empirical
    distribution functions, in the direction of the alternative.

    Attributes
    ----------
    alternative : Alternative
        Alternative hypothesis; GREATER means that first tends to be larger. Unlike
        SciPy's ks_2samp, this refers to the values, not to the distribution
        functions.
    """

    alternative: Alternative = Alternative.TWO_SIDED

    min_samples = 1

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(Alternative, alternative=self.alternative)

    @override
    def _compute(self, first: Float64Array, second: Float64Array) -> HypothesisTestResult:
        # Larger values lower the distribution function, so SciPy takes the
        # alternative of second relative to first.
        return HypothesisTestResult.from_outcome(
            stats.ks_2samp(second, first, alternative=self.alternative.option_name)
        )
