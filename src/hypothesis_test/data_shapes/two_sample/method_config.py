from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from .method import TwoSampleMethod
from .test import TwoSampleTest


@dataclass(frozen=True, eq=False)
class TwoSampleMethodConfig(MethodConfig[TwoSampleMethod, TwoSampleTest]):
    """
    A two-sample test method and its options, as written in a config section.

    Attributes
    ----------
    method : TwoSampleMethod
        The method, written by value, such as ``MannWhitneyU``.
    parameters : dict[str, object | None]
        Fields of the method's test dataclass; missing fields take their defaults.
    """

    @override
    def _test_type(self) -> type[TwoSampleTest]:
        return TwoSampleTest.type_of(self.method)
