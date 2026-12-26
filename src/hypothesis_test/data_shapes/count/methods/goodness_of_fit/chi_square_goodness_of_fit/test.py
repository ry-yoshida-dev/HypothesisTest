import math
from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array, Int64Array
from parameter_validator import ParameterValidator
from scipy import stats

from ......results import HypothesisTestResult
from ....divergence_statistic import DivergenceStatistic
from ....method import CountMethod
from ....test import CountTest


@dataclass(frozen=True)
class ChiSquareGoodnessOfFit(CountTest, method=CountMethod.CHI_SQUARE_GOODNESS_OF_FIT):
    """
    Chi-square goodness-of-fit test of whether categories occur with given proportions.

    Takes the frequency of each category. The chi-square approximation needs
    expected frequencies of about five or more.

    Attributes
    ----------
    expected_proportions : tuple[float, ...] | None
        Proportion of each category under the null hypothesis, positive and summing to
        1; None for equal proportions.
    divergence : DivergenceStatistic
        Statistic that compares observed and expected frequencies.
    """

    expected_proportions: tuple[float, ...] | None = None
    divergence: DivergenceStatistic = DivergenceStatistic.PEARSON

    shape = (None,)

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(DivergenceStatistic, divergence=self.divergence)
        if self.expected_proportions is None:
            return
        object.__setattr__(self, "expected_proportions", tuple(self.expected_proportions))
        ParameterValidator.require_open_unit_interval(
            **{
                f"expected_proportions[{index}]": value
                for index, value in enumerate(self.expected_proportions)
            }
        )
        if not math.isclose(math.fsum(self.expected_proportions), 1.0, abs_tol=1e-9):
            raise ValueError(
                f"expected_proportions must sum to 1, got {math.fsum(self.expected_proportions)}"
            )

    @override
    def _require_compatible(self, counts: Int64Array) -> None:
        if self.expected_proportions is not None and len(self.expected_proportions) != counts.size:
            raise ValueError(
                f"counts has {counts.size} categories, but expected_proportions has {len(self.expected_proportions)}"
            )

    @override
    def _compute(self, counts: Int64Array) -> HypothesisTestResult:
        proportions: Float64Array = (
            np.full(counts.size, 1 / counts.size)
            if self.expected_proportions is None
            else np.array(self.expected_proportions, dtype=np.float64)
        )
        expected: Float64Array = proportions / np.sum(proportions) * np.sum(counts)
        return HypothesisTestResult.from_outcome(
            stats.power_divergence(counts, expected, lambda_=self.divergence.option_name),
            degrees_of_freedom=counts.size - 1,
        )
