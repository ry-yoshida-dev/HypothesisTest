# methods

## Overview

Concrete `MultiSampleTest`s, one folder per family.

## Components

| Component | Description |
|-----------|-------------|
| [location/](./location/README.md) | Tests of whether several samples are centered alike. |
| [variance/](./variance/README.md) | Tests of whether several populations have equal variances. |

## Examples

```python
from hypothesis_test import Friedman, KruskalWallis, Levene

print(KruskalWallis().run(first, second, third).p_value)
print(Levene().run_grouped(scores, groups).p_value)
print(Friedman().run_grouped(scores, conditions, subjects).p_value)
```
