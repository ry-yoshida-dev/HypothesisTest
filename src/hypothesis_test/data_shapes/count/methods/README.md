# methods

## Overview

Concrete `CountTest`s, one folder per family.

## Components

| Component | Description |
|-----------|-------------|
| [goodness_of_fit/](./goodness_of_fit/README.md) | Tests of whether the categories of one variable occur with given proportions. |
| [contingency_table/](./contingency_table/README.md) | Tests on the cells of a contingency table. |

## Examples

```python
from hypothesis_test import Binomial, ChiSquareIndependence

print(ChiSquareIndependence().run([[12, 5], [7, 14]]).p_value)
print(Binomial(expected_proportion=0.3).run([18, 32]).confidence_interval)
```
