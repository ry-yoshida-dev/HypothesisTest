# hypothesis_test

## Overview

Hypothesis tests behind one API: the tests grouped by the shape of their data, their YAML presets, and the alternative hypothesis, results, reference distributions, p-value tools, and validation they share.

## Components

| Component | Description |
|-----------|-------------|
| [alternative.py](./alternative.py) | `Alternative`, the alternative hypothesis, shared by tests, distributions, and p-values. |
| [data_shapes/](./data_shapes/README.md) | The tests, one folder per shape of data. |
| [config/](./config/README.md) | YAML presets of every test at its defaults. |
| [results/](./results/README.md) | `HypothesisTestResult` and `ConfidenceInterval`. |
| [distributions/](./distributions/README.md) | Reference distributions of t and z statistics. |
| [p_values/](./p_values/README.md) | Monte Carlo p-values and adjustments for multiple comparisons. |
| [validation/](./validation/README.md) | Runtime checks of the data passed to tests. |
