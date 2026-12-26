# config

## Overview

YAML presets holding every option of each test at its default, mirroring the shapes and families of [data_shapes/](../data_shapes/README.md). Each names the method and its parameters, and builds through the method config of its shape: `OneSampleMethodConfig`, `TwoSampleMethodConfig`, `MultiSampleMethodConfig`, or `CountMethodConfig`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [one_sample/](./one_sample) | `location/`: `t`, `wilcoxon_signed_rank`, `sign`; `normality/`: `shapiro_wilk`, `dagostino_pearson`, `jarque_bera` |
| [two_sample/](./two_sample) | `location/`: `t`, `mann_whitney_u`, `brunner_munzel`; `distribution/`: `kolmogorov_smirnov`, `cramer_von_mises` |
| [multi_sample/](./multi_sample) | `location/`: `one_way_anova`, `alexander_govern`, `kruskal_wallis`, `friedman`; `variance/`: `levene`, `bartlett`, `fligner_killeen` |
| [count/](./count) | `goodness_of_fit/`: `chi_square_goodness_of_fit`, `binomial`; `contingency_table/`: `chi_square_independence`, `fisher_exact`, `mcnemar` |

## Examples

```yaml
comparison:
  method: MannWhitneyU
  parameters:
    alternative: greater
```

```python
from dictconfig_handler import DictConfigHandler
from hypothesis_test import TwoSampleMethodConfig

test = DictConfigHandler(cfg).build_dataclass(TwoSampleMethodConfig, "comparison").build_test()
print(test.run(treated, control).p_value)
```
