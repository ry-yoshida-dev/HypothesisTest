from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from .method import OneSampleMethod
from .test import OneSampleTest


@dataclass(frozen=True, eq=False)
class OneSampleMethodConfig(MethodConfig[OneSampleMethod, OneSampleTest]):
    """
    A one-sample test method and its options, as written in a config section.

    Attributes
    ----------
    method : OneSampleMethod
        The method, written by value, such as ``WilcoxonSignedRank``.
    parameters : dict[str, object | None]
        Fields of the method's test dataclass; missing fields take their defaults.
    """

    @override
    def _test_type(self) -> type[OneSampleTest]:
        return OneSampleTest.type_of(self.method)
