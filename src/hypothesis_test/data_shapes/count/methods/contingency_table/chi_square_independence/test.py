from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Int64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ......results import HypothesisTestResult
from ....divergence_statistic import DivergenceStatistic
from ....method import CountMethod
from ....test import CountTest


@dataclass(frozen=True)
class ChiSquareIndependence(CountTest, method=CountMethod.CHI_SQUARE_INDEPENDENCE):
    """
    Chi-square test of whether the row and column variables of a contingency table are independent.

    The chi-square approximation needs expected frequencies of about five or more;
    use `FisherExact` for small 2 x 2 tables. Undefined when a row or a column has
    no observations.

    Attributes
    ----------
    divergence : DivergenceStatistic
        Statistic that compares observed and expected frequencies.
    is_corrected : bool
        Whether to apply Yates' continuity correction, which only affects 2 x 2
        tables.
    """

    divergence: DivergenceStatistic = DivergenceStatistic.PEARSON
    is_corrected: bool = True

    shape = (None, None)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(DivergenceStatistic, divergence=self.divergence)
        ParameterValidator.require_booleans(is_corrected=self.is_corrected)

    @override
    def _is_defined(self, counts: Int64Array) -> bool:
        return bool(np.all(np.sum(counts, axis=0) > 0) and np.all(np.sum(counts, axis=1) > 0))

    @override
    def _compute(self, counts: Int64Array) -> HypothesisTestResult:
        outcome = stats.chi2_contingency(
            counts, correction=self.is_corrected, lambda_=self.divergence.option_name
        )
        return HypothesisTestResult.from_outcome(outcome, degrees_of_freedom=float(outcome.dof))
