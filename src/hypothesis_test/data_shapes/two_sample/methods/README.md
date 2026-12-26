# methods

## Overview

Concrete `TwoSampleTest`s, one folder per family.

## Components

| Component | Description |
|-----------|-------------|
| [location/](./location/README.md) | Tests of whether one sample tends to take larger values than the other. |
| [distribution/](./distribution/README.md) | Tests of whether two samples come from one distribution, against any difference. |

## Examples

```python
from hypothesis_test import Alternative, MannWhitneyU, TwoSampleT

print(TwoSampleT(alternative=Alternative.GREATER).run(treated, control).confidence_interval)
print(MannWhitneyU().run(treated, control).p_value)
```
