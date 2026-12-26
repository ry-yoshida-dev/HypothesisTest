from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import override

from dataclass_initializer import DataclassInitializer


@dataclass(frozen=True, eq=False)
class MethodConfig[M: Enum, T](ABC):
    """
    A test method and its options, as written in a config section.

    Builds from a section such as ``{method: MannWhitneyU, parameters: {alternative: less}}``
    through DataclassInitializer or DictConfigHandler. The options are validated on
    construction, and two configs are equal when they build equal tests.

    Attributes
    ----------
    method : M
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's test dataclass; missing fields take their defaults.
    """

    method: M
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_test()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return self.build_test() == other.build_test()

    @override
    def __hash__(self) -> int:
        return hash(self.build_test())

    def build_test(self) -> T:
        """
        Build the test of the method.

        Returns
        -------
        T
            The test, with the given options and defaults for the rest.

        Raises
        ------
        TypeError
            If an option has the wrong type.
        ValueError
            If an option is not a field of the method's test or has an invalid value.
        """
        return DataclassInitializer.build(self._test_type(), self.parameters)

    @abstractmethod
    def _test_type(self) -> type[T]:
        """
        Get the test class of the method.

        Returns
        -------
        type[T]
            The registered test class.
        """
