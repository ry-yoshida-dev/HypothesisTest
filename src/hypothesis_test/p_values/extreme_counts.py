from dataclasses import dataclass

from array_type import Int64Array


@dataclass(frozen=True)
class ExtremeCounts:
    """
    Numbers of simulated statistics at or beyond each observed statistic on either side.

    Attributes
    ----------
    greater : Int64Array
        Per observation, the number of simulated statistics greater than or equal to the
        observed one, of shape (n,).
    less : Int64Array
        Per observation, the number of simulated statistics less than or equal to the
        observed one, of shape (n,).
    """

    greater: Int64Array
    less: Int64Array
