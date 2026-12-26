# data_shapes

## Overview

Hypothesis tests, one folder per shape of the data they take, and the config section that names a test and its options.

## Components

| Component | Description |
|-----------|-------------|
| [method_config.py](./method_config.py) | `MethodConfig`, the abstract config section of a method and its options. |
| [one_sample/](./one_sample/README.md) | Tests of one sample, or of the differences of paired samples. |
| [two_sample/](./two_sample/README.md) | Tests of two independent samples. |
| [multi_sample/](./multi_sample/README.md) | Tests of several samples, or of repeated measures of the same subjects. |
| [count/](./count/README.md) | Tests of categorical data summarized as frequencies. |
