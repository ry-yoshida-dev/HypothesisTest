from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike

from ...results import HypothesisTestResult
from ...validation import DataValidator
from .method import OneSampleMethod


class OneSampleTest(ABC):
    """
    Test of a hypothesis about the distribution of one sample.

    A paired test is a one-sample test of the differences between pairs, which
    `run_paired` takes. Concrete tests are frozen dataclasses of their options, and name
    their method in the class statement, such as ``method=OneSampleMethod.T``, which
    registers them for `type_of`. They implement only the computation on validated data
    that the test is defined for; this class handles validation and undefined cases.

    Attributes
    ----------
    method : OneSampleMethod
        The method the concrete test implements.
    min_samples : int
        Fewest observations for which the test is defined.
    """

    min_samples: ClassVar[int] = 2

    method: ClassVar[OneSampleMethod]
    _types: ClassVar[dict[OneSampleMethod, type[OneSampleTest]]] = {}

    def __init_subclass__(cls, *, method: OneSampleMethod) -> None:
        super().__init_subclass__()
        if method in OneSampleTest._types:
            raise TypeError(f"{method.value} already has a test")
        cls.method = method
        OneSampleTest._types[method] = cls

    @staticmethod
    def type_of(method: OneSampleMethod) -> type[OneSampleTest]:
        """
        Get the test class of a method.

        Parameters
        ----------
        method : OneSampleMethod
            The method.

        Returns
        -------
        type[OneSampleTest]
            The registered test class.
        """
        return OneSampleTest._types[method]

    def run(self, sample: ArrayLike) -> HypothesisTestResult:
        """
        Run the test on one sample.

        Parameters
        ----------
        sample : ArrayLike
            The one-dimensional observations.

        Returns
        -------
        HypothesisTestResult
            The outcome; its statistic is None when the test is undefined for the
            sample, such as when it has too few observations.

        Raises
        ------
        TypeError
            If the sample is not numeric.
        ValueError
            If the sample is not one-dimensional, is empty, or is not finite.
        """
        return self._run_validated(DataValidator.to_sample(sample, "sample"))

    def run_paired(self, first: ArrayLike, second: ArrayLike) -> HypothesisTestResult:
        """
        Run the test on the differences between paired observations.

        Parameters
        ----------
        first : ArrayLike
            The first observation of each pair, such as before a treatment.
        second : ArrayLike
            The second observation of each pair, aligned with first.

        Returns
        -------
        HypothesisTestResult
            The outcome on first - second, as from `run`.

        Raises
        ------
        TypeError
            If an observation set is not numeric.
        ValueError
            If an observation set is invalid as for `run`, or the two are not aligned.
        """
        first_values: Float64Array = DataValidator.to_sample(first, "first")
        second_values: Float64Array = DataValidator.to_sample(second, "second")
        if first_values.size != second_values.size:
            raise ValueError(
                f"first and second must have the same length, got {first_values.size} and {second_values.size}"
            )
        return self._run_validated(first_values - second_values)

    def _run_validated(self, sample: Float64Array) -> HypothesisTestResult:
        if sample.size < self.min_samples:
            return HypothesisTestResult(statistic=None)
        # Extreme or degenerate data that validation allows ends as NaN or infinity.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if not self._is_defined(sample):
                return HypothesisTestResult(statistic=None)
            return self._compute(sample)

    def _is_defined(self, sample: Float64Array) -> bool:
        # Tests that are undefined for some data, such as constant samples, override this.
        _ = sample
        return True

    @abstractmethod
    def _compute(self, sample: Float64Array) -> HypothesisTestResult:
        """
        Compute the test on validated data.

        Parameters
        ----------
        sample : Float64Array
            The observations.

        Returns
        -------
        HypothesisTestResult
            The outcome.
        """
