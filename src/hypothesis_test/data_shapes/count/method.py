from enum import Enum


class CountMethod(Enum):
    """
    Method of a count test, naming its concrete test class.

    Attributes
    ----------
    CHI_SQUARE_GOODNESS_OF_FIT
        Chi-square goodness-of-fit test.
    BINOMIAL
        Exact binomial test.
    CHI_SQUARE_INDEPENDENCE
        Chi-square test of independence.
    FISHER_EXACT
        Fisher's exact test.
    MCNEMAR
        McNemar's test.
    """

    CHI_SQUARE_GOODNESS_OF_FIT = "ChiSquareGoodnessOfFit"
    BINOMIAL = "Binomial"
    CHI_SQUARE_INDEPENDENCE = "ChiSquareIndependence"
    FISHER_EXACT = "FisherExact"
    MCNEMAR = "McNemar"
