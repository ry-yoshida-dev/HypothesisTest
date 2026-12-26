from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from .method import CountMethod
from .test import CountTest


@dataclass(frozen=True, eq=False)
class CountMethodConfig(MethodConfig[CountMethod, CountTest]):
    """
    A count test method and its options, as written in a config section.

    Attributes
    ----------
    method : CountMethod
        The method, written by value, such as ``Binomial``.
    parameters : dict[str, object | None]
        Fields of the method's test dataclass; missing fields take their defaults.
    """

    @override
    def _test_type(self) -> type[CountTest]:
        return CountTest.type_of(self.method)
