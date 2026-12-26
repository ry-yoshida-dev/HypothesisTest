# multi_sample

## Overview

Tests of several samples, or of repeated measures of the same subjects.

## Components

| Component | Description |
|-----------|-------------|
| [test.py](./test.py) | `MultiSampleTest`, the abstract test, which validates the data and handles undefined cases. |
| [method.py](./method.py) | `MultiSampleMethod`, the names of the concrete tests in config sections. |
| [method_config.py](./method_config.py) | `MultiSampleMethodConfig`, a method and its options as written in a config section. |
| [methods/](./methods/README.md) | Concrete `MultiSampleTest`s. |
