from enum import Enum


class MultiSampleMethod(Enum):
    """
    Method of a multi-sample test, naming its concrete test class.

    Attributes
    ----------
    ONE_WAY_ANOVA
        One-way analysis of variance.
    ALEXANDER_GOVERN
        Alexander-Govern test.
    KRUSKAL_WALLIS
        Kruskal-Wallis H test.
    FRIEDMAN
        Friedman test of repeated measures.
    LEVENE
        Levene's test of equal variances.
    BARTLETT
        Bartlett's test of equal variances.
    FLIGNER_KILLEEN
        Fligner-Killeen test of equal variances.
    """

    ONE_WAY_ANOVA = "OneWayAnova"
    ALEXANDER_GOVERN = "AlexanderGovern"
    KRUSKAL_WALLIS = "KruskalWallis"
    FRIEDMAN = "Friedman"
    LEVENE = "Levene"
    BARTLETT = "Bartlett"
    FLIGNER_KILLEEN = "FlignerKilleen"
