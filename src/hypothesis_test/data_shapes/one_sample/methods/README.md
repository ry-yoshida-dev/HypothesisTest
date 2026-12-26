# methods

## Overview

Concrete `OneSampleTest`s, one folder per family.

## Components

| Component | Description |
|-----------|-------------|
| [location/](./location/README.md) | Tests of where one sample is centered. |
| [normality/](./normality/README.md) | Tests of whether one sample comes from a normal distribution. |

## Examples

```python
from hypothesis_test import Alternative, OneSampleT, ShapiroWilk

print(ShapiroWilk().run_paired(after, before).p_value)
print(OneSampleT(alternative=Alternative.GREATER).run_paired(after, before).p_value)
```
