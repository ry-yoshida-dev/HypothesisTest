from enum import Enum


class TwoSampleMethod(Enum):
    """
    Method of a two-sample test, naming its concrete test class.

    Attributes
    ----------
    T
        Two-sample t-test.
    MANN_WHITNEY_U
        Mann-Whitney U test.
    BRUNNER_MUNZEL
        Brunner-Munzel test.
    KOLMOGOROV_SMIRNOV
        Two-sample Kolmogorov-Smirnov test.
    CRAMER_VON_MISES
        Two-sample Cramér-von Mises test.
    """

    T = "T"
    MANN_WHITNEY_U = "MannWhitneyU"
    BRUNNER_MUNZEL = "BrunnerMunzel"
    KOLMOGOROV_SMIRNOV = "KolmogorovSmirnov"
    CRAMER_VON_MISES = "CramerVonMises"
