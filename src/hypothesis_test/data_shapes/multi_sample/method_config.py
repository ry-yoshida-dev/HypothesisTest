from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from .method import MultiSampleMethod
from .test import MultiSampleTest


@dataclass(frozen=True, eq=False)
class MultiSampleMethodConfig(MethodConfig[MultiSampleMethod, MultiSampleTest]):
    """
    A multi-sample test method and its options, as written in a config section.

    Attributes
    ----------
    method : MultiSampleMethod
        The method, written by value, such as ``AlexanderGovern``.
    parameters : dict[str, object | None]
        Fields of the method's test dataclass; missing fields take their defaults.
    """

    @override
    def _test_type(self) -> type[MultiSampleTest]:
        return MultiSampleTest.type_of(self.method)
