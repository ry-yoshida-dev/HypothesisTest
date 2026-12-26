from enum import Enum


class OneSampleMethod(Enum):
    """
    Method of a one-sample test, naming its concrete test class.

    Attributes
    ----------
    T
        One-sample t-test.
    WILCOXON_SIGNED_RANK
        Wilcoxon signed-rank test.
    SIGN
        Sign test.
    SHAPIRO_WILK
        Shapiro-Wilk test of normality.
    DAGOSTINO_PEARSON
        D'Agostino-Pearson test of normality.
    JARQUE_BERA
        Jarque-Bera test of normality.
    """

    T = "T"
    WILCOXON_SIGNED_RANK = "WilcoxonSignedRank"
    SIGN = "Sign"
    SHAPIRO_WILK = "ShapiroWilk"
    DAGOSTINO_PEARSON = "DAgostinoPearson"
    JARQUE_BERA = "JarqueBera"
